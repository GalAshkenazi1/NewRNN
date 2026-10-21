# plots.jl — figures for Q2.
#
#  * one figure PER ALPHA: both counts vs raw gain g, on one shared count axis,
#    mean over realizations with +/-1 standard error, both transitions marked.
#  * delta(alpha): g*_MLE - g*_eig, averaged over REALIZATION-LEVEL deltas, with SEM.
#  * ratio(alpha): the dimensionless companion, comparable across alpha.
#  * pairwise: g*_MLE vs g*_eig per realization, with the identity line.

using DataFrames, CSV, Statistics, JSON, Plots

"""
    plot_alpha_panel(summary, transitions, alpha; N=nothing) -> Plot

Both counts against raw gain for a single alpha. Shared y-axis = number of modes, so the two
curves are directly comparable: how many directions are unstable vs how many are chaotic.
"""
function plot_alpha_panel(summary::DataFrame, transitions::DataFrame, alpha::Real; N = nothing)
    s = sort(summary[summary.alpha .== alpha, :], :g)
    isempty(s) && error("no summary rows for alpha=$alpha")
    t = transitions[transitions.alpha .== alpha, :]

    plt = plot(s.g, s.n_eig_outside_mean; ribbon = s.n_eig_outside_sem,
               label = "# |eig| > 1  (fixed-point instability)",
               lw = 2, color = :steelblue, fillalpha = 0.25,
               xlabel = "gain g", ylabel = "number of modes",
               title = "alpha = $alpha" * (N === nothing ? "" : "   (N = $N)"),
               legend = :topleft)
    plot!(plt, s.g, s.n_lyap_positive_mean; ribbon = s.n_lyap_positive_sem,
          label = "# Lyapunov > 0  (chaos)", lw = 2, color = :firebrick, fillalpha = 0.25)

    if !isempty(t)
        ge = mean(skipmissing(t.g_star_eig))
        vline!(plt, [ge]; ls = :dash, color = :steelblue, lw = 2, label = "g*_eig = $(round(ge; digits=3))")
        gm_all = [x for x in t.g_star_mle if x isa Real && isfinite(x)]
        if !isempty(gm_all)
            gm = mean(gm_all)
            vline!(plt, [gm]; ls = :dash, color = :firebrick, lw = 2, label = "g*_MLE = $(round(gm; digits=3))")
        end
        gt_all = [x for x in t.g_star_theory if x isa Real && isfinite(x)]
        if !isempty(gt_all)
            gt = mean(gt_all)
            vline!(plt, [gt]; ls = :dot, color = :gray, label = "g*_theory = $(round(gt; digits=3))")
        end
    end
    return plt
end

"""
    plot_delta(delta_df; ratio=false) -> Plot

delta(alpha) = g*_MLE - g*_eig (mean over realization-level deltas, +/- SEM). With `ratio=true`,
plots the dimensionless g*_MLE / g*_eig instead, which stays comparable across alpha.
"""
function plot_delta(delta_df::DataFrame; ratio::Bool = false)
    d = sort(delta_df, :alpha)
    y, e, lab, h = ratio ?
        (d.ratio_mean, d.ratio_sem, "g*_MLE / g*_eig", 1.0) :
        (d.delta_mean, d.delta_sem, "g*_MLE - g*_eig", 0.0)
    plt = plot(d.alpha, y; yerror = e, marker = :circle, lw = 2, color = :purple,
               xlabel = "alpha", ylabel = lab, legend = false,
               title = ratio ? "Transition gap (ratio) vs alpha" : "Transition gap vs alpha")
    hline!(plt, [h]; ls = :dot, color = :gray)
    return plt
end

"""
    plot_pairwise(transitions) -> Plot

Per-realization g*_MLE against g*_eig with the identity line: points above the line are
realizations whose chaos onset lags the loss of fixed-point stability.
"""
function plot_pairwise(transitions::DataFrame)
    t = transitions[[x isa Real && isfinite(x) for x in transitions.g_star_mle], :]
    plt = scatter(t.g_star_eig, t.g_star_mle; group = t.alpha, marker = :circle, ms = 5,
                  xlabel = "g*_eig  (1 / rho(W0))", ylabel = "g*_MLE  (MLE zero crossing)",
                  title = "Per-realization transition pairs", legend = :bottomright)
    lo = minimum(vcat(t.g_star_eig, t.g_star_mle)); hi = maximum(vcat(t.g_star_eig, t.g_star_mle))
    plot!(plt, [lo, hi], [lo, hi]; ls = :dash, color = :black, label = "identity")
    return plt
end

"""
    make_all_plots(outdir) -> Vector{String}

Read a sweep directory and write every figure into `<outdir>/figures/`.
"""
function make_all_plots(outdir::String)
    summary = CSV.read(joinpath(outdir, "summary.csv"), DataFrame)
    transitions = CSV.read(joinpath(outdir, "transitions.csv"), DataFrame)
    figdir = joinpath(outdir, "figures"); mkpath(figdir)
    written = String[]

    N = nothing
    cfgp = joinpath(outdir, "config.json")
    if isfile(cfgp)
        try; N = JSON.parsefile(cfgp)["config"]["N"]; catch; end
    end

    for a in sort(unique(summary.alpha))
        p = plot_alpha_panel(summary, transitions, a; N = N)
        f = joinpath(figdir, "alpha_$(a).png"); savefig(p, f); push!(written, f)
    end

    d = build_delta(transitions)
    CSV.write(joinpath(outdir, "delta_by_alpha.csv"), d)
    for (r, name) in ((false, "delta_vs_alpha.png"), (true, "ratio_vs_alpha.png"))
        f = joinpath(figdir, name); savefig(plot_delta(d; ratio = r), f); push!(written, f)
    end
    f = joinpath(figdir, "pairwise_transitions.png"); savefig(plot_pairwise(transitions), f); push!(written, f)
    return written
end
