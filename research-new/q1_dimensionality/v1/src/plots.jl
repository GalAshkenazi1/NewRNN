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

# M is ORDINAL, not categorical: the subsets are nested and ordered, so the colour must carry
# magnitude. A sequential one-hue ramp (light = few neurons, dark = many) does that; cycling
# categorical hues over 9 series would not, and would imply 9 unrelated conditions.
# Steps are the validated blue ramp 250..700 -- the light end stops at 250 so every line clears
# 2:1 contrast on a white canvas (validated: `validate_palette.js ... --ordinal --mode light`).
const M_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
                "#256abf", "#1c5cab", "#184f95", "#0d366b"]

"""
    mcolor(M, all_Ms) -> Colorant

Colour for subset size `M`, positioned by its RANK within `all_Ms` rather than by its value, so
the ramp is used end to end whatever M grid a run happens to carry.
"""
function mcolor(M, all_Ms)
    ms = sort(unique(all_Ms))
    i  = findfirst(==(M), ms)
    i === nothing && return parse(Colorant, "#898781")
    n = length(ms)
    j = n == 1 ? 1 : 1 + round(Int, (i - 1) * (length(M_RAMP) - 1) / (n - 1))
    return parse(Colorant, M_RAMP[j])
end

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
    plot_dg_by_m(summary, alpha; metric = :pr_cov_sb, bands = true) -> Plot

D against the gain ladder at **one alpha**, one curve per subset size M.

The complement of `plot_dg`, which fixes M and draws one curve per alpha. Fixing alpha instead
and sweeping M answers the question the other view cannot: *does the shape of D(g) depend on how
much of the network you observe, or only its height?* Parallel curves mean subsampling rescales
dimensionality without distorting the transition; curves that converge or cross near the
landmarks mean the measured transition itself depends on M -- which would undercut any claim made
from a single M.

As in `plot_dg`, x is the ladder rung, not raw `g` or `u`: the ordered and chaotic rungs are
defined as multiples of each realization's *own* `g*_eig` / `g*_MLE`, so their `u` varies across
realizations (only the window rungs and the two landmarks sit at a fixed `u`). The rung is the
only x shared by every realization in the group.

Curves are coloured by a sequential ramp because M is ordinal -- light = few neurons observed,
dark = the whole network.
"""
function plot_dg_by_m(summary::DataFrame, alpha::Real; metric::Symbol = :pr_cov_sb,
                      bands::Bool = true)
    sub = summary[summary.alpha .== alpha, :]
    isempty(sub) && throw(ArgumentError("no rows with alpha=$alpha"))
    hasproperty(sub, Symbol(metric, :_median)) ||
        throw(ArgumentError("summary lacks $(metric)_median"))
    ref   = sort(unique(select(sub, [:gain_index, :label])), :gain_index)
    all_M = sort(unique(sub.M))
    plt = plot(; yscale = _yscale(metric), xlabel = "gain ladder rung",
               ylabel = mlabel(metric),
               title = "D vs gain at α = $alpha  (one curve per M)", titlefontsize = 11,
               legend = :outertopright, legendfontsize = 7, size = (980, 560),
               xticks = (ref.gain_index, ref.label), xrotation = 45,
               left_margin = 5Plots.mm, bottom_margin = 14Plots.mm, right_margin = 3Plots.mm)
    for lab in ("g*_eig", "g*_MLE")
        i = findfirst(==(lab), ref.label)
        i === nothing || vline!(plt, [ref.gain_index[i]]; ls = :dot, color = :black,
                                lw = 1, label = lab)
    end
    for grp in groupby(sort(sub, :gain_index), :M)
        M = first(grp.M)
        c = mcolor(M, all_M)
        # Error bars take the series colour, not the default black: with 9 overlapping curves a
        # black whisker cannot be attributed to its line, and the bars then read as a single
        # grey mass rather than as per-M uncertainty.
        plot!(plt, grp.gain_index, grp[!, Symbol(metric, :_median)];
              yerror = bands ? _band(grp, metric) : nothing,
              marker = :circle, ms = 3, lw = 2, color = c,
              markerstrokecolor = c, linecolor = c, label = "M = $M")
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
    res = analyze_run(run_dir)
    summary = res.summary
    written = String[]
    sane(s) = replace(s, " " => "", "*" => "", "=" => "", "." => "p", "x" => "x")

    # Figures live in a fixed four-group tree, one level of subfolder per group keyed by the
    # variable that is HELD FIXED in that group (M, alpha, or the gain rung). Each leaf folder
    # therefore holds one file per metric, so "show me every metric at M=512" is one directory
    # rather than a filename-prefix search across a flat pile of ~120 PNGs.
    #
    #   figures/dg_M/dg_M512/dg_M512_pr_cov_sb.png     D vs gain   at fixed M      (curve/alpha)
    #   figures/dgM_a/dgM_a2p0/dgM_a2p0_pr_cov_sb.png  D vs gain   at fixed alpha  (curve/M)
    #   figures/dm_GAIN/dm_gstarMLE/dm_gstarMLE_...png D vs M      at fixed rung
    #   figures/var_inq/var_inq_gstarMLE/prratio_...   PR(:pear)/PR(:cov) at fixed rung
    save(group, leaf, name, plt) = begin
        dir = joinpath(outdir, group, leaf)
        mkpath(dir)
        f = joinpath(dir, name)
        savefig(plt, f)
        push!(written, f)
    end

    metrics_present = [q for q in (:pr_cov_sb, :pr_cov, :pr_pear_sb, :svca_ev_n, :svca_slope)
                       if hasproperty(summary, Symbol(q, :_median))]

    key_rungs = all_rungs ? unique(summary.label) :
        intersect(unique(summary.label),
                  ["eig x 0.7", "g*_eig", "u = 0.1", "g*_MLE", "mle x 1.35"])
    key_Ms = all_rungs ? unique(summary.M) :
        intersect(unique(summary.M), [8, 64, 512, maximum(summary.M)])

    for lab in key_rungs, q in metrics_present
        leaf = "dm_$(sane(lab))"
        save("dm_GAIN", leaf, "$(leaf)_$(q).png", plot_dm(summary, lab; metric = q))
    end
    for M in key_Ms, q in metrics_present
        leaf = "dg_M$(M)"
        save("dg_M", leaf, "$(leaf)_$(q).png", plot_dg(summary, M; metric = q))
    end
    # The transposed view: one alpha per figure, one curve per M. Drawn for every alpha (there
    # are only a handful) because it is the view that shows whether the SHAPE of D(g) -- not just
    # its height -- depends on how much of the network is observed.
    for a in sort(unique(summary.alpha)), q in metrics_present
        leaf = "dgM_a$(sane(string(a)))"
        save("dgM_a", leaf, "$(leaf)_$(q).png", plot_dg_by_m(summary, a; metric = q))
    end
    # Variance inequality: the landmark rungs by default, every rung under `all_rungs`
    # (it follows the same switch as the other three groups rather than being pinned to three).
    vi_rungs = all_rungs ? unique(summary.label) :
        intersect(unique(summary.label), ["g*_eig", "g*_MLE", "eig x 0.7"])
    for lab in vi_rungs
        save("var_inq", "var_inq_$(sane(lab))", "prratio_$(sane(lab)).png",
             plot_pr_ratio(summary, lab))
    end
    return written
end
