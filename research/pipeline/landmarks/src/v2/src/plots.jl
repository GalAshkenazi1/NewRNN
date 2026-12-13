# plots.jl — figures for the Q2 critical-gain study (v2 analysis layer).
#
# One function draws the critical-gain curves, with each of the three criteria individually
# toggleable, so {g*_MLE, g*_eig} and {g*_MLE, g*_eigenmass} are two CALL SITES rather than two
# functions. Every plot can show the median (default), the mean, or both.

include(joinpath(@__DIR__, "analysis.jl"))
using Plots

# Which statistic to draw, and with which uncertainty band.
#   :median -> median + bootstrap percentile CI   (default; these are heavy-tailed quantities)
#   :mean   -> mean + SEM                         (comparability with the published v1 figures)
#   :both   -> median solid, mean lighter/dashed
const STAT_OPTIONS = (:median, :mean, :both)

_series(summary, q, stat) = stat === :mean ?
    (summary[!, Symbol(q, :_mean)], summary[!, Symbol(q, :_sem)]) :
    (summary[!, Symbol(q, :_median)],
     (summary[!, Symbol(q, :_median)] .- summary[!, Symbol(q, :_ci_lo)],
      summary[!, Symbol(q, :_ci_hi)] .- summary[!, Symbol(q, :_median)]))

const GAIN_STYLE = Dict(
    :g_star_eig       => (:steelblue, :circle,  "g*_eig  (first |eig| > 1)"),
    :g_star_eigenmass => (:seagreen,  :square,  "g*_eigenmass  (fraction of modes outside)"),
    :g_star_mle       => (:firebrick, :diamond, "g*_MLE  (largest exponent crosses 0)"),
)

"""
    plot_critical_gains(summary; show_eig=true, show_eigenmass=true, show_mle=true,
                        stat=:median, p=nothing, title="Critical gain vs alpha") -> Plot

All three critical-gain criteria against alpha on one axis, each switchable:

```julia
plot_critical_gains(s)                              # all three, median
plot_critical_gains(s; show_eigenmass = false)      # {g*_MLE, g*_eig}
plot_critical_gains(s; show_eig = false)            # {g*_MLE, g*_eigenmass}
plot_critical_gains(s; stat = :both)                # median and mean overlaid
```

`stat = :median` uses the bootstrap percentile CI (asymmetric, as the distributions are skewed);
`:mean` uses ±SEM. `p` only annotates the eigen-mass label with the fraction used.
"""
function plot_critical_gains(summary::DataFrame;
                             show_eig::Bool = true, show_eigenmass::Bool = true,
                             show_mle::Bool = true, stat::Symbol = :median,
                             p = nothing, title::String = "Critical gain vs alpha")
    stat in STAT_OPTIONS || throw(ArgumentError("stat must be one of $STAT_OPTIONS, got :$stat"))
    wanted = [q for (q, on) in ((:g_star_eig, show_eig), (:g_star_eigenmass, show_eigenmass),
                                (:g_star_mle, show_mle)) if on && hasproperty(summary, Symbol(q, :_median))]
    isempty(wanted) && throw(ArgumentError("every series is switched off (or missing from summary)"))

    plt = plot(; xlabel = "α  (Lévy stability index)", ylabel = "critical gain  g",
               title = title, titlefontsize = 11, legend = :topleft,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)

    for q in wanted
        colour, mk, lab = GAIN_STYLE[q]
        if q === :g_star_eigenmass && p !== nothing
            lab = "g*_eigenmass  (p = $(round(100p; digits = 2))% of modes)"
        end
        for which in (stat === :both ? (:median, :mean) : (stat,))
            y, err = _series(summary, q, which)
            plot!(plt, summary.alpha, y; yerror = err, marker = mk, ms = 5,
                  lw = which === :median ? 2 : 1,
                  ls = which === :median ? :solid : :dash,
                  alpha = which === :median ? 1.0 : 0.55,
                  color = colour,
                  label = stat === :both ? "$lab  [$which]" : lab)
        end
    end
    return plt
end

"""
    plot_delta(summary; vs = :eig, stat = :median, ratio = false) -> Plot

Gap between the chaos onset and an eigenvalue criterion: `delta = g*_MLE − g*_eig` (`vs = :eig`)
or `delta_mass = g*_MLE − g*_eigenmass` (`vs = :mass`). With `ratio = true`, plots the
dimensionless ratio instead, which stays comparable across alpha.

Note the reference line: `delta = 0` (or `ratio = 1`) is where the two criteria coincide. Points
below it mean chaos begins *before* that eigenvalue threshold is reached.
"""
function plot_delta(summary::DataFrame; vs::Symbol = :eig, stat::Symbol = :median,
                    ratio::Bool = false)
    vs in (:eig, :mass) || throw(ArgumentError("vs must be :eig or :mass"))
    q = ratio ? (vs === :eig ? :ratio : :ratio_mass) : (vs === :eig ? :delta : :delta_mass)
    hasproperty(summary, Symbol(q, :_median)) || throw(ArgumentError("summary lacks $q"))
    against = vs === :eig ? "g*_eig" : "g*_eigenmass"

    plt = plot(; xlabel = "α  (Lévy stability index)",
               ylabel = ratio ? "g*_MLE / $against" : "g*_MLE − $against",
               title = "Transition gap vs $against", titlefontsize = 11, legend = :topleft,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    for which in (stat === :both ? (:median, :mean) : (stat,))
        y, err = _series(summary, q, which)
        plot!(plt, summary.alpha, y; yerror = err, marker = :circle, ms = 5,
              lw = which === :median ? 2 : 1, ls = which === :median ? :solid : :dash,
              alpha = which === :median ? 1.0 : 0.55, color = :purple, label = String(which))
    end
    hline!(plt, [ratio ? 1.0 : 0.0]; ls = :dot, color = :gray, label = "criteria coincide")
    return plt
end

"""
    plot_window_prevalence(units) -> Plot

Fraction of realizations whose MLE(g) curve is non-monotonic (`not_mono`), against alpha — the
periodic-window signature of low-dimensional chaos. In v1 this runs 7/8 at α=1 to 0/8 at α=2.
"""
function plot_window_prevalence(units::DataFrame)
    w = window_prevalence(units)
    plt = bar(w.alpha, w.fraction; bar_width = 0.04, color = :darkorange, legend = false,
              xlabel = "α  (Lévy stability index)",
              ylabel = "fraction of runs with non-monotonic MLE(g)",
              title = "Periodic-window prevalence", titlefontsize = 11,
              ylims = (0, 1.05), left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    for r in eachrow(w)
        annotate!(plt, r.alpha, r.fraction + 0.05,
                  text("$(r.n_not_mono)/$(r.n)", 7, :center))
    end
    return plt
end

"""
    plot_mle_curves(counts, picks) -> Plot

MLE against gain for chosen units — used to show a clean monotone curve beside a windowed one.
`picks` is a vector of `(alpha, realization)` tuples.
"""
function plot_mle_curves(counts::DataFrame, picks::Vector{<:Tuple})
    plt = plot(; xlabel = "gain g", ylabel = "largest Lyapunov exponent",
               title = "MLE(g): monotone vs windowed", titlefontsize = 11, legend = :topleft,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    for (a, r) in picks
        s = sort(counts[(counts.alpha .== a) .& (counts.realization .== r), :], :g)
        isempty(s) && continue
        plot!(plt, s.g, s.mle; marker = :circle, ms = 3, lw = 2,
              label = "α=$a, r=$r")
    end
    hline!(plt, [0.0]; ls = :dot, color = :black, label = "MLE = 0")
    return plt
end

# Spaced geometrically, not uniformly: the fraction of modes outside at chaos onset is ~1-2% for
# alpha <= 1.9 but jumps to 8.3% at alpha=1.95 and 16.3% at alpha=2.0, so the ladder needs fine
# resolution near 1% AND a ceiling above 16% for the bands to enclose g*_MLE at every alpha.
const MASS_LADDER = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]

"""
    mass_gradient_levels(run_dir, units; ps = MASS_LADDER, stat = :median) -> NamedTuple

`g*_eigenmass` evaluated at a LADDER of mass fractions, per alpha: `(; alpha, ps, g_eig, g_mass)`
where `g_mass[i, j]` is the gain at which fraction `ps[j]` of modes has left the unit circle for
`alpha[i]`. `g_eig` is the `p -> 0` limit (`1/rho`), which anchors the bottom of the ladder.

Recomputed from the saved `|lambda(W0)|` of every realization, so any ladder can be drawn after
the fact without re-simulating. Reading ~1350 spectra takes a few tens of seconds.
"""
function mass_gradient_levels(run_dir::String, units::DataFrame;
                              ps = MASS_LADDER, stat::Symbol = :median)
    agg = stat === :mean ? _mn : _med_p
    alphas = sort(unique(units.alpha))
    psv = collect(float.(ps))
    g_mass = fill(NaN, length(alphas), length(psv))
    g_eig  = fill(NaN, length(alphas))
    for (i, a) in enumerate(alphas)
        cols = [Float64[] for _ in psv]
        eig  = Float64[]
        for r in units[units.alpha .== a, :realization]
            ae = read_abs_eigs(run_dir, a, r)
            isempty(ae) && continue
            push!(eig, 1 / maximum(ae))
            for (j, p) in enumerate(psv)
                push!(cols[j], g_star_eigenmass_of(ae, p))
            end
        end
        g_eig[i] = agg(eig)
        for j in eachindex(psv)
            g_mass[i, j] = agg(cols[j])
        end
    end
    return (; alpha = alphas, ps = psv, g_eig, g_mass)
end

"""
    plot_mass_gradient(lv, summary; stat = :median, title = ...) -> Plot

`g*_eig` and `g*_MLE` against alpha, over a shaded **mass gradient**: each band is the gain range
within which successive percentages of eigenvalues leave the unit circle (1%, 2%, ... from
`mass_gradient_levels`). Where the `g*_MLE` line falls inside that stack answers, directly and
visually, *how much* of the spectrum must escape before the dynamics actually turn chaotic.

Bands replace the single `g*_eigenmass` line of `plot_critical_gains(; show_eig = false)`: the
criterion is a continuum in `p`, and shading shows the whole continuum rather than one slice.
"""
function plot_mass_gradient(lv::NamedTuple, summary::DataFrame; stat::Symbol = :median,
                            title::String = "Critical gain over the eigenvalue-mass gradient")
    plt = plot(; xlabel = "α  (Lévy stability index)", ylabel = "critical gain  g",
               title = title, titlefontsize = 11, legend = :topleft, legendfontsize = 7,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)

    # Stack the bands outward from 1/rho, growing MORE opaque with the mass fraction: a few
    # escaped modes barely tint the background, a fifth of the spectrum reads as solid.
    lower = lv.g_eig
    nb = length(lv.ps)
    for j in 1:nb
        upper = lv.g_mass[:, j]
        plot!(plt, lv.alpha, upper; fillrange = lower, color = :seagreen,
              fillalpha = 0.10 + 0.45 * (j - 1) / max(nb - 1, 1),
              linealpha = 0.30, lw = 0.8, linecolor = :seagreen,
              label = "≤ $(round(100 * lv.ps[j]; digits = 2))% of modes outside")
        lower = upper
    end

    for (q, colour, mk, lab) in ((:g_star_eig, :steelblue, :circle, "g*_eig  (first |eig| > 1)"),
                                 (:g_star_mle, :firebrick, :diamond, "g*_MLE  (chaos onset)"))
        hasproperty(summary, Symbol(q, :_median)) || continue
        y, err = _series(summary, q, stat === :both ? :median : stat)
        plot!(plt, summary.alpha, y; yerror = err, marker = mk, ms = 5, lw = 2,
              color = colour, label = lab)
    end
    return plt
end

"""
    probe_curves(run_dir) -> DataFrame

The saved bisection probe curves, reshaped into the `counts` layout (`alpha`, `realization`, `g`,
`mle`). Mode B writes no per-gain rows, so this is what lets a Mode B run feed `plot_mle_curves`.
Note the gains are the probe points only (8-13 per unit), not a dense grid.
"""
function probe_curves(run_dir::String)
    pd = joinpath(run_dir, "probes")
    rows = NamedTuple[]
    isdir(pd) || return DataFrame(alpha = Float64[], realization = Int[], g = Float64[],
                                  mle = Float64[])
    for f in readdir(pd)
        m = match(r"^probe_a([0-9.]+)_r(\d+)\.npz$", f)
        m === nothing && continue
        d = npzread(joinpath(pd, f))
        a, r = parse(Float64, m[1]), parse(Int, m[2])
        for (g, v) in zip(d["probe_gains"], d["probe_mles"])
            push!(rows, (; alpha = a, realization = r, g = Float64(g), mle = Float64(v)))
        end
    end
    return sort(DataFrame(rows), [:alpha, :realization, :g])
end

"""
    generate_run_figures(run_dir; outdir = run_dir/figures) -> Vector{String}

Figures and summary tables for a finished v2 run, built from `units.csv` plus the saved probe
curves — nothing is re-simulated. Mirrors `regenerate_v1_figures`, but reads the v2 schema, where
`g_star_eigenmass` and `not_mono` are already columns rather than things to recompute.
"""
function generate_run_figures(run_dir::String;
                              outdir::String = joinpath(run_dir, "figures"),
                              mass_ps = MASS_LADDER)
    mkpath(outdir)
    units = CSV.read(joinpath(run_dir, "units.csv"), DataFrame)
    summary = summarize_gains(units)
    p = hasproperty(units, :eigenmass_p) ? first(units.eigenmass_p) : 0.01

    CSV.write(joinpath(run_dir, "summary.csv"), summary)
    CSV.write(joinpath(run_dir, "window_prevalence.csv"), window_prevalence(units))

    written = String[]
    save(name, plt) = (f = joinpath(outdir, name); savefig(plt, f); push!(written, f))
    n_per = nrow(units) ÷ length(unique(units.alpha))
    ttl = "$(nrow(units)) units, $n_per per alpha"

    for (st, nm) in ((:median, "critical_gains_median.png"), (:mean, "critical_gains_mean.png"),
                     (:both, "critical_gains_both.png"))
        save(nm, plot_critical_gains(summary; stat = st, p = p,
                                     title = "Critical gain vs alpha  ($ttl, $st)"))
    end
    save("critical_gains_mle_vs_eig.png",
         plot_critical_gains(summary; show_eigenmass = false, p = p))
    save("critical_gains_mle_vs_eigenmass.png",
         plot_critical_gains(summary; show_eig = false, p = p))

    for st in (:median, :mean)
        save("delta_$(st).png",      plot_delta(summary; vs = :eig,  stat = st))
        save("delta_mass_$(st).png", plot_delta(summary; vs = :mass, stat = st))
        save("ratio_$(st).png",      plot_delta(summary; vs = :eig,  stat = st, ratio = true))
        save("ratio_mass_$(st).png", plot_delta(summary; vs = :mass, stat = st, ratio = true))
    end

    save("window_prevalence.png", plot_window_prevalence(units))

    lv = mass_gradient_levels(run_dir, units; ps = mass_ps)
    save("mass_gradient.png", plot_mass_gradient(lv, summary))
    CSV.write(joinpath(run_dir, "mass_gradient_levels.csv"),
              DataFrame([:alpha => lv.alpha, :g_star_eig => lv.g_eig,
                         (Symbol("g_p", replace(string(p), "." => "")) => lv.g_mass[:, j]
                          for (j, p) in enumerate(lv.ps))...]))

    # One monotone unit beside a windowed one, from the probe curves.
    pc = probe_curves(run_dir)
    if !isempty(pc)
        mono = units[.!units.not_mono .&& units.alpha .== maximum(units.alpha), :]
        wind = units[units.not_mono .&& units.alpha .== minimum(units.alpha), :]
        picks = Tuple[]
        isempty(mono) || push!(picks, (first(mono.alpha), first(mono.realization)))
        isempty(wind) || push!(picks, (first(wind.alpha), first(wind.realization)))
        isempty(picks) || save("mle_probe_examples.png", plot_mle_curves(pc, picks))
    end
    return written
end

"""
    regenerate_v1_figures(v1_dir, outdir; p = 0.01) -> Vector{String}

Rebuild the v1 figures under the new schema — median, mean, and the eigen-mass criterion —
**entirely from data already on disk** (v1 saved `eigvals(W₀)` and the full MLE curves, so nothing
is re-simulated). Writes tables and figures into `outdir` and returns the figure paths.
"""
function regenerate_v1_figures(v1_dir::String, outdir::String; p::Real = 0.01)
    mkpath(outdir); figdir = joinpath(outdir, "figures"); mkpath(figdir)
    units = retrofit_v1(v1_dir; p = p)
    summary = summarize_gains(units)
    counts = CSV.read(joinpath(v1_dir, "counts.csv"), DataFrame)

    CSV.write(joinpath(outdir, "units_retrofit.csv"), units)
    CSV.write(joinpath(outdir, "summary.csv"), summary)
    CSV.write(joinpath(outdir, "window_prevalence.csv"), window_prevalence(units))

    written = String[]
    save(name, plt) = (f = joinpath(figdir, name); savefig(plt, f); push!(written, f))

    for (st, nm) in ((:median, "critical_gains_median.png"), (:mean, "critical_gains_mean.png"),
                     (:both, "critical_gains_both.png"))
        save(nm, plot_critical_gains(summary; stat = st, p = p,
                                     title = "Critical gain vs alpha  (N=2000, v1 data, $st)"))
    end
    save("critical_gains_mle_vs_eig.png",
         plot_critical_gains(summary; show_eigenmass = false, p = p))
    save("critical_gains_mle_vs_eigenmass.png",
         plot_critical_gains(summary; show_eig = false, p = p))

    for st in (:median, :mean)
        save("delta_$(st).png", plot_delta(summary; vs = :eig, stat = st))
        save("delta_mass_$(st).png", plot_delta(summary; vs = :mass, stat = st))
        save("ratio_$(st).png", plot_delta(summary; vs = :eig, stat = st, ratio = true))
        save("ratio_mass_$(st).png", plot_delta(summary; vs = :mass, stat = st, ratio = true))
    end

    save("window_prevalence.png", plot_window_prevalence(units))
    nm = units[units.not_mono, :]
    picks = Tuple[(2.0, 1)]
    isempty(nm) || push!(picks, (first(nm.alpha), first(nm.realization)))
    save("mle_curve_examples.png", plot_mle_curves(counts, picks))

    open(joinpath(outdir, "README.md"), "w") do io
        println(io, """
        # v1 re-analysis (regenerated, no re-simulation)

        Rebuilt from `$(basename(v1_dir))` using the saved `eigvals(W0)` and MLE curves.
        Eigen-mass fraction p = $p.

        **Supersedes** these v1 figures, which use means and lack the eigen-mass criterion:
        `delta_vs_alpha.png`, `ratio_vs_alpha.png`, `critical_gains_vs_alpha.png`.

        Primary statistic is the **median** with a bootstrap percentile CI: these are
        heavy-tailed quantities where a single draw dominates the mean (alpha=1 mean ratio
        71.9 vs median 1.04). Mean versions are kept for comparison only.
        """)
    end
    return written
end
