# plots.jl — figures for Q2.
#
#  * one figure PER ALPHA: both counts vs raw gain g, on one shared count axis,
#    mean over realizations with +/-1 standard error, both transitions marked.
#  * delta(alpha): g*_MLE - g*_eig, averaged over REALIZATION-LEVEL deltas, with SEM.
#  * ratio(alpha): the dimensionless companion, comparable across alpha.
#  * pairwise: g*_MLE vs g*_eig per realization, with the identity line.

using DataFrames, CSV, Statistics, JSON, NPZ, Plots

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

# Linear interpolation of ys(xs) at x, clamped at the ends.
function _interp_at(xs::AbstractVector, ys::AbstractVector, x::Real)
    x <= first(xs) && return float(first(ys))
    x >= last(xs)  && return float(last(ys))
    for i in 1:(length(xs) - 1)
        if xs[i] <= x <= xs[i + 1]
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return float(ys[i]) + t * (float(ys[i + 1]) - float(ys[i]))
        end
    end
    return NaN
end

"""
    n_eig_outside_at_gmle(outdir, transitions; counts=nothing) -> DataFrame

Per realization: how many Jacobian eigenvalues are **already outside the unit circle at that
realization's own `g*_MLE`** — i.e. how many modes have lost stability by the time chaos begins.

This turns the transition gap into a *mode count* rather than a gain difference, and in the
partial v1 data it is markedly less noisy than `delta` — plausibly because it never divides by the
outlier-driven `ρ(W₀)`.

Computed **exactly** from the saved `eigvals(W₀)` when `spectra/eigs_a<alpha>_r<r>.npz` exists
(`count(|λ| > 1/g*_MLE)`, using `eigvals(g·W₀) = g·eigvals(W₀)`); falls back to interpolating the
`n_eig_outside` curve out of `counts` when the spectra files are absent.
"""
function n_eig_outside_at_gmle(outdir::String, transitions::DataFrame; counts = nothing)
    rows = NamedTuple[]
    for r in eachrow(transitions)
        gm = r.g_star_mle
        (gm isa Real && isfinite(gm) && gm > 0) || continue
        f = joinpath(outdir, "spectra", "eigs_a$(r.alpha)_r$(r.realization).npz")
        n_out = if isfile(f)
            d = npzread(f)
            count(>(1 / gm), sqrt.(d["re"] .^ 2 .+ d["im"] .^ 2))   # exact
        elseif counts !== nothing
            s = sort(counts[(counts.alpha .== r.alpha) .&
                            (counts.realization .== r.realization), :], :g)
            nrow(s) < 2 ? nothing : _interp_at(s.g, s.n_eig_outside, gm)
        else
            nothing
        end
        n_out === nothing && continue
        push!(rows, (; alpha = r.alpha, realization = r.realization,
                     g_star_eig = r.g_star_eig, g_star_mle = gm,
                     n_eig_outside_at_gmle = n_out))
    end
    return DataFrame(rows)
end

"""
    plot_n_eig_at_gmle(per_real; logscale=false) -> Plot

Unstable modes present at the onset of chaos, against alpha. Mean ± SEM plus the median — the
distribution is right-skewed (heavy-tailed `ρ`), so the median is the more trustworthy line.
"""
function plot_n_eig_at_gmle(per_real::DataFrame; logscale::Bool = false)
    o = sort(combine(groupby(per_real, :alpha),
                     :n_eig_outside_at_gmle => (v -> _mn(v))  => :m,
                     :n_eig_outside_at_gmle => (v -> _sem(v)) => :s,
                     :n_eig_outside_at_gmle => (v -> _med_p(v)) => :md,
                     nrow => :n), :alpha)
    ylab = "# |eig| > 1  at  g*_MLE"
    plt = if logscale
        plot(o.alpha, max.(o.m, 0.5); marker = :circle, ms = 6, lw = 2, color = :darkorange,
             yscale = :log10, label = "mean",
             title = "Unstable modes at the onset of chaos (log scale)", titlefontsize = 11,
             xlabel = "α  (Lévy stability index)", ylabel = ylab * "  (log)", legend = :topleft)
    else
        plot(o.alpha, o.m; yerror = o.s, marker = :circle, ms = 6, lw = 2, color = :darkorange,
             label = "mean ± SEM",
             title = "Unstable modes at the onset of chaos", titlefontsize = 11,
             xlabel = "α  (Lévy stability index)", ylabel = ylab, legend = :topleft)
    end
    plot!(plt, o.alpha, logscale ? max.(o.md, 0.5) : o.md;
          marker = :diamond, ms = 5, lw = 2, ls = :dash, color = :navy, label = "median")
    return plt
end

_med_p(v) = (f = [x for x in v if x isa Real && isfinite(x)]; isempty(f) ? NaN : median(f))

"""
    plot_transition_gains(transitions; show_theory=true) -> Plot

Both critical gains against alpha on one axis: `g*_eig` (an eigenvalue leaves the unit circle) and
`g*_MLE` (the largest Lyapunov exponent crosses zero), each as mean ± SEM over realizations, with
`g*_theory` for reference.

The shaded band between the two curves is the gain window in which the fixed point has already
lost stability but the dynamics are not yet chaotic — the quantity Q2 exists to measure.

Note `g*_theory` (`predict_critical_gain`) is a linearization-at-the-fixed-point criterion, so it
tracks `g*_eig`, not `g*_MLE`; it is not a predictor of chaos onset.
"""
function plot_transition_gains(transitions::DataFrame; show_theory::Bool = true)
    o = sort(combine(groupby(transitions, :alpha),
                     :g_star_eig    => (v -> _mn(v))  => :ge,
                     :g_star_eig    => (v -> _sem(v)) => :ge_sem,
                     :g_star_mle    => (v -> _mn(v))  => :gm,
                     :g_star_mle    => (v -> _sem(v)) => :gm_sem,
                     :g_star_theory => (v -> _mn(v))  => :gt,
                     nrow => :n), :alpha)

    plt = plot(o.alpha, o.gm; fillrange = o.ge, fillalpha = 0.18, fillcolor = :gray,
               linealpha = 0, label = "unstable but not yet chaotic",
               xlabel = "α  (Lévy stability index)", ylabel = "critical gain  g",
               title = "Two definitions of the critical gain", titlefontsize = 11,
               legend = :topleft, left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    plot!(plt, o.alpha, o.ge; yerror = o.ge_sem, marker = :circle, ms = 5, lw = 2,
          color = :steelblue, label = "g*_eig   (|eig| leaves unit circle)")
    plot!(plt, o.alpha, o.gm; yerror = o.gm_sem, marker = :diamond, ms = 5, lw = 2,
          color = :firebrick, label = "g*_MLE  (MLE crosses 0)")
    if show_theory && any(x -> x isa Real && isfinite(x), o.gt)
        plot!(plt, o.alpha, o.gt; lw = 2, ls = :dot, color = :gray40, label = "g*_theory")
    end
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

    # Both critical gains vs alpha, with the "unstable but not yet chaotic" band between them.
    f = joinpath(figdir, "critical_gains_vs_alpha.png")
    savefig(plot_transition_gains(transitions), f); push!(written, f)

    # Unstable modes already present at the onset of chaos (mode-count view of the gap).
    cpath = joinpath(outdir, "counts.csv")
    cdf = isfile(cpath) ? CSV.read(cpath, DataFrame) : nothing
    ne = n_eig_outside_at_gmle(outdir, transitions; counts = cdf)
    if !isempty(ne)
        CSV.write(joinpath(outdir, "n_eig_outside_at_gmle.csv"), ne)
        for (lg, name) in ((false, "n_eig_outside_at_gmle.png"), (true, "n_eig_outside_at_gmle_log.png"))
            f = joinpath(figdir, name)
            savefig(plot_n_eig_at_gmle(ne; logscale = lg), f)
            push!(written, f)
        end
    end
    return written
end
