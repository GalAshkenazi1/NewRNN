# plots.jl — v3 figures.
#
# The set is deliberately smaller than v2's 16. Dropped: everything built on `g*_eigenmass`
# (including the mass gradient) and every ratio plot. `g_star_eigenmass` is still COMPUTED -- it is
# free from the same eigendecomposition -- it is simply not drawn.
#
# Two figures must be built from the UNFILTERED frame, and getting this wrong silently destroys
# the study's headline:
#
#   window_prevalence   non-monotone units ARE the excluded ones, so a prevalence computed after
#                       filtering reads 0 by construction. The real number (v2's 230/1350 falling
#                       to ~7/1350 under the resolved rule) is the direct answer to the PI's
#                       double-crossing question, and it only exists before exclusion.
#   mle_curve_examples  its whole point is to show one kept monotone unit beside one excluded
#                       non-monotone unit. The kept frame contains no such second unit.

include(joinpath(@__DIR__, "analysis.jl"))
using Plots, NPZ, Printf

const C_EIG, C_MLE, C_SEB = :steelblue, :firebrick, :darkorange

# v2's published run, for the window-prevalence comparison only. Absent => that figure falls back
# to v3's bars alone rather than failing.
const V2_UNITS_CSV_DEFAULT = abspath(joinpath(@__DIR__, "..", "..", "v2", "results",
                                              "q2v2_mle_20261102T120953", "units.csv"))
const C_KEPT = :gray70
# Disjoint, colour-blind-safe-ish categories for the stacked exclusion bars.
const C_REASON = Dict("no_resolved_negative" => :slateblue,
                      "no_resolved_positive" => :darkorange,
                      "start_multistable"    => :seagreen,
                      "non_monotone"         => :firebrick,
                      "bisect_inconsistent"  => :mediumpurple,
                      "hit_maxiter"          => :gray40)

_err(summary, q, stat) = stat === :mean ?
    (summary[!, Symbol(q, :_mean)], summary[!, Symbol(q, :_sem)]) :
    (summary[!, Symbol(q, :_median)],
     (summary[!, Symbol(q, :_median)] .- summary[!, Symbol(q, :_ci_lo)],
      summary[!, Symbol(q, :_ci_hi)] .- summary[!, Symbol(q, :_median)]))

_mlecol(rule) = rule === :seboot ? :g_star_mle_seboot : :g_star_mle
_deltacol(rule) = rule === :seboot ? :delta_seboot : :delta
_rulelab(rule) = rule === :seboot ? "resolved sign, 3×se_boot" : "resolved sign, thr = 1e-3"

"""
    plot_critical_gains(summary; stat, rule, title) -> Plot

`g*_eig` and `g*_MLE` against alpha. No eigen-mass series.
"""
function plot_critical_gains(summary::DataFrame; stat::Symbol = :median,
                             rule::Symbol = :const, title::String = "Critical gain vs α")
    plt = plot(; xlabel = "α  (Lévy stability index)", ylabel = "critical gain  g",
               title = title, titlefontsize = 11, legend = :topleft,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    for (q, col, mk, lab) in ((:g_star_eig, C_EIG, :circle, "g*_eig  (first |eig| > 1)"),
                              (_mlecol(rule), rule === :seboot ? C_SEB : C_MLE, :diamond,
                               "g*_MLE  ($(_rulelab(rule)))"))
        hasproperty(summary, Symbol(q, :_median)) || continue
        y, e = _err(summary, q, stat)
        plot!(plt, summary.alpha, y; yerror = e, marker = mk, ms = 5, lw = 2, color = col,
              label = lab)
    end
    return plt
end

"""
    plot_delta(summary; stat, rule) -> Plot

`g*_MLE − g*_eig`: how far above the eigenvalue criterion chaos actually starts.
"""
function plot_delta(summary::DataFrame; stat::Symbol = :median, rule::Symbol = :const)
    q = _deltacol(rule)
    y, e = _err(summary, q, stat)
    plt = plot(summary.alpha, y; yerror = e, marker = :diamond, ms = 5, lw = 2,
               color = rule === :seboot ? C_SEB : C_MLE, label = "$stat",
               xlabel = "α  (Lévy stability index)", ylabel = "g*_MLE − g*_eig",
               title = "Transition gap vs g*_eig  ($(_rulelab(rule)), $stat)",
               titlefontsize = 11, legend = :topright,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    hline!(plt, [0.0]; ls = :dash, color = :gray50, label = "criteria coincide")
    return plt
end

"""
    plot_exclusions(tbl) -> Plot

Stacked counts per alpha, by reason. The categories are disjoint (a unit reports one reason, fixed
by `EXCLUSION_CATEGORIES` priority), so the bars sum to the number of units.
"""
function plot_exclusions(tbl::DataFrame)
    present = [c for c in EXCLUSION_CATEGORIES
               if hasproperty(tbl, Symbol(c)) && sum(tbl[!, Symbol(c)]) > 0]
    # Segments are drawn as cumulative TOTALS in reverse order, largest first, so each later bar
    # paints over the one below it. `fillto` is the obvious way to stack and it silently fails to
    # clip here, which produced a chart where every bar was the colour of its last segment.
    segs = vcat([("kept", Float64.(tbl.n_kept), C_KEPT)],
                [(c, Float64.(tbl[!, Symbol(c)]), C_REASON[c]) for c in present])
    tops = cumsum(hcat([v for (_, v, _) in segs]...); dims = 2)
    x = 1:nrow(tbl)
    ymax = maximum(tops[:, end])
    plt = plot(; xlabel = "α  (Lévy stability index)", ylabel = "units",
               title = "Excluded units per α, by reason", titlefontsize = 11,
               legend = :outertopright, xticks = (x, string.(tbl.alpha)),
               ylims = (0, ymax * 1.14), size = (1000, 430),
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    for j in length(segs):-1:1
        name, _, col = segs[j]
        bar!(plt, x, tops[:, j]; bar_width = 0.68, color = col, lc = :white,
             label = name == "kept" ? "kept" : get(PRETTY_REASON, name, name))
    end
    for i in x
        n = tbl.n_excluded[i]
        # Just the number. "$n excl." is wide enough that neighbouring labels overlapped into
        # an unreadable run ("65 excl72 excl55 excl"); the axis title already says "excluded".
        n > 0 && annotate!(plt, i, tops[i, end] + 0.025 * ymax,
                           text(string(n), 7, :center, :bottom))
    end
    return plt
end

"""
    plot_transition_window(units; rule) -> Plot

The band [g_minus, g_plus], and whether the measurement could resolve it.

THE BAND IS NOT AN ERROR BAR. The pilot established that lambda(g) rises to ~0 from below at
g*_eig and then hugs zero (about -5e-5) across 10-30% of the gain axis before climbing -- real,
not noise: at 4x accumulation the error bar falls 4x while the plateau values do not move, a fixed
start reproduces it, and the state is nowhere saturated. g_minus has median ~0.9925*g*_eig, i.e.
g*_eig itself. So the band runs from the eigenvalue instability to true chaos onset and its width
is a RESULT -- the transition window -- not an uncertainty.

LEFT   the window per network, in units of g/g*_eig: the bar spans g_minus to g_plus, and the
       marker is g*_MLE = g_plus, the onset.
RIGHT  the window width as a percentage of g*_MLE, coloured by thr_over_se = threshold / se_boot
       at the band edges. THIS is the panel about measurement reliability: where thr_over_se
       approaches 1 the threshold is no better than the noise and that unit's window is not
       trustworthy, which is the low-alpha tail.
"""
function plot_transition_window(units::DataFrame; rule::Symbol = :const)
    k = kept(units; rule = rule)
    gm = rule === :seboot ? :g_minus_seboot : :g_minus
    gp = rule === :seboot ? :g_plus_seboot  : :g_plus
    ms = _mlecol(rule)

    v  = k[!, ms] ./ k.g_star_eig
    lo = k[!, gm] ./ k.g_star_eig
    hi = k[!, gp] ./ k.g_star_eig
    good = isfinite.(v) .& isfinite.(lo) .& isfinite.(hi)
    # Seeded jitter: alpha is categorical here, and an unseeded spread would make the figure
    # differ between regenerations of the same data.
    rng = Xoshiro(20261117)

    p1 = scatter(k.alpha[good] .+ 0.012 .* randn(rng, count(good)), v[good];
                 yerror = (v[good] .- lo[good], hi[good] .- v[good]),
                 ms = 2.4, msw = 0.4, mc = rule === :seboot ? C_SEB : C_MLE,
                 lc = :gray65, alpha = 0.55, label = "",
                 xlabel = "α", ylabel = "g / g*_eig   (log)",
                 # Explicit ticks: the log default labels them 10^0.0, 10^0.5, which is unreadable
                 # for a ratio whose whole story is "1.17 at alpha=2, 1.88 at alpha=1".
                 yscale = :log10, yticks = ([1, 1.2, 1.5, 2, 3, 5, 10, 20],
                                            ["1", "1.2", "1.5", "2", "3", "5", "10", "20"]),
                 title = "Transition window: g*_eig → chaos onset", titlefontsize = 10)
    hline!(p1, [1.0]; ls = :dash, color = :gray50, label = "g*_eig")
    # A LOG y-axis, because the ratio distribution is heavy-tailed in exactly the way the networks
    # are: a handful of outlier-rho units reach g/g*_eig ~ 21, and on a linear axis they flatten
    # the other 1000 points onto the baseline -- the bulk of the result becomes invisible in
    # service of five dots. Log keeps both. (The ratio is strictly positive, so log is safe.)
    medv = combine(groupby(DataFrame(alpha = k.alpha[good], v = v[good]), :alpha),
                   :v => median => :v)
    sort!(medv, :alpha)
    plot!(p1, medv.alpha, medv.v; lw = 2, color = :black, label = "median")

    w = 100 .* (k[!, gp] .- k[!, gm]) ./ k[!, ms]
    tos = hasproperty(k, :thr_over_se) ? Float64.(coalesce.(k.thr_over_se, NaN)) : fill(NaN, nrow(k))
    # thr_over_se is +Inf when se_boot is exactly 0 (a trajectory frozen on a fixed point). Those
    # units are real and must stay on the chart, so the colour scale is clamped rather than the
    # points dropped -- filtering on isfinite would silently delete them.
    tosc = clamp.(tos, 1e-3, 1e4)
    g2 = isfinite.(w) .& .!isnan.(tos)
    p2 = scatter(k.alpha[g2] .+ 0.012 .* randn(rng, count(g2)), w[g2];
                 zcolor = log10.(tosc[g2]), ms = 3.0, msw = 0.2,
                 c = :viridis, label = "", colorbar_title = "log₁₀(thr / se_boot)",
                 xlabel = "α", ylabel = "window width  (% of g*_MLE)",
                 title = "Window width, and whether thr beats the noise", titlefontsize = 10)
    med = combine(groupby(DataFrame(alpha = k.alpha[g2], w = w[g2]), :alpha),
                  :w => median => :w)
    # `groupby` returns groups in order of FIRST APPEARANCE in the frame, not sorted. Plotting
    # them unsorted drew the median as a zigzag that crossed itself several times and looked like
    # scatter rather than a trend.
    sort!(med, :alpha)
    plot!(p2, med.alpha, med.w; lw = 2, color = :black, label = "median")

    return plot(p1, p2; layout = (1, 2), size = (1050, 430),
                left_margin = 6Plots.mm, bottom_margin = 5Plots.mm)
end

"""
    plot_window_prevalence(wp; rule, ref) -> Plot

Fraction of units whose MLE(g) crosses zero more than once. MUST come from the unfiltered frame:
non-monotone units are precisely the ones exclusion removes, so a prevalence computed after
filtering reads 0 by construction.

`ref` is v2's published count per alpha, drawn beside v3's. This figure answers the PI's Oct-10
double-crossing question, and it answers it by COMPARISON -- v3's bars alone are a row of near-zeros
that say nothing about what they replaced. The published rule's clean monotone rise with heavier
tails reads as a genuine heavy-tail signature; nearly all of it is the unresolved-sign artifact.
"""
function plot_window_prevalence(wp::DataFrame; rule::Symbol = :const,
                                ref::Union{Nothing,DataFrame} = nothing)
    x = 1:nrow(wp)
    has_ref = ref !== nothing && nrow(ref) > 0
    rf = has_ref ? [begin
                        j = findfirst(==(a), ref.alpha)
                        j === nothing ? 0.0 : Float64(ref.fraction[j])
                    end for a in wp.alpha] : Float64[]
    rn = has_ref ? [begin
                        j = findfirst(==(a), ref.alpha)
                        j === nothing ? 0 : Int(ref.n_not_mono[j])
                    end for a in wp.alpha] : Int[]

    # Scaled to the data, not to 1.0. The published fractions peak at ~0.33 and v3's at ~0.03, so a
    # 0..1 axis renders every bar as a hairline and the comparison cannot be read.
    top = max(maximum(wp.fraction), has_ref ? maximum(rf) : 0.0)
    ymax = max(0.05, top * 1.30)

    plt = plot(; xlabel = "α  (Lévy stability index)",
               ylabel = "fraction with non-monotonic MLE(g)",
               title = "Periodic-window prevalence  (all units, before exclusion)",
               titlefontsize = 11, xticks = (x, string.(wp.alpha)), ylims = (0, ymax),
               legend = :topright, size = (860, 440),
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    if has_ref
        bar!(plt, x .- 0.18, rf; bar_width = 0.34, color = :gray65, lc = :white,
             label = "v2 published (first raw sign change)")
        bar!(plt, x .+ 0.18, wp.fraction; bar_width = 0.34, color = C_MLE, lc = :white,
             label = "v3 ($(_rulelab(rule)))")
        for i in x
            annotate!(plt, i - 0.18, rf[i] + 0.018 * ymax,
                      text("$(rn[i])", 6.5, :center, :bottom, :gray40))
            annotate!(plt, i + 0.18, wp.fraction[i] + 0.018 * ymax,
                      text("$(wp.n_not_mono[i])", 6.5, :center, :bottom, C_MLE))
        end
        annotate!(plt, 1.0, ymax * 0.93,
                  text("totals:  v2 $(sum(rn))/$(sum(wp.n))   →   v3 " *
                       "$(sum(wp.n_not_mono))/$(sum(wp.n))", 8, :left, :bottom))
    else
        bar!(plt, x, wp.fraction; bar_width = 0.6, color = C_MLE, lc = :white, label = "")
        for i in x
            annotate!(plt, i, wp.fraction[i] + 0.018 * ymax,
                      text("$(wp.n_not_mono[i])/$(wp.n[i])", 7, :center, :bottom))
        end
    end
    return plt
end

"""
    v2_window_prevalence(path) -> Union{Nothing,DataFrame}

v2's published `not_mono` count per alpha, for the comparison above. Returns `nothing` if the
published run is not on this machine, in which case the figure falls back to v3's bars alone.
"""
function v2_window_prevalence(path::String)
    isfile(path) || return nothing
    v2 = CSV.read(path, DataFrame)
    hasproperty(v2, :not_mono) || return nothing
    out = combine(groupby(v2, :alpha)) do g
        nm = count(x -> coalesce(x, false) === true, g.not_mono)
        (n = nrow(g), n_not_mono = nm, fraction = nm / nrow(g))
    end
    return sort!(out, :alpha)
end

"""
    plot_curve_examples(run_dir, units, picks; thr, rule) -> Plot

The rule itself, drawn on measured curves, so the correction is checkable by eye rather than taken
on trust. One panel per unit, four units chosen to show the cases that matter rather than the
prettiest ones.

Each panel is one network's measured λ against gain, with gain in units of `g/g*_eig` so panels
are directly comparable across α -- the raw gains differ by 4x between α=1 and α=2 and curves
plotted on absolute gain sit side by side instead of on top of each other, which is what made the
first version of this figure unreadable.

The shaded band is ±thr: a point inside it is UNRESOLVED, abstains, and is drawn hollow. It
neither votes for a crossing nor blocks one -- that abstention is the entire correction. Vertical
lines mark `g_minus` (last resolved orderly) and `g_plus` (first resolved chaotic, = reported
onset); the stretch between them is the transition window.

y is clipped to ±20·thr. On the full range the band is ~1/500th of the axis and collapses into the
zero line, so the figure cannot show the one thing it exists to show. The excursion outside the
clip is visible in `critical_gains_*.png` instead.
"""
function plot_curve_examples(run_dir::String, units::DataFrame, picks::Vector{<:Tuple};
                             thr::Float64 = 1e-3, rule::Symbol = :const)
    gm = rule === :seboot ? :g_minus_seboot : :g_minus
    gp = rule === :seboot ? :g_plus_seboot  : :g_plus
    ecol = rule === :seboot ? :excluded_seboot : :excluded
    rcol = rule === :seboot ? :exclusion_reason_seboot : :exclusion_reason

    panels = Plots.Plot[]
    for (a, r) in picks
        f = joinpath(run_dir, "probes", "probe_a$(a)_r$(r).npz")
        isfile(f) || continue
        z = npzread(f)
        row = units[(units.alpha .== a) .& (units.realization .== r), :]
        isempty(row) && continue
        geig = Float64(row.g_star_eig[1])

        g = Float64.(haskey(z, "all_gains") ? z["all_gains"] : z["probe_gains"])
        m = Float64.(haskey(z, "all_mles")  ? z["all_mles"]  : z["probe_mles"])
        # Variant >= 1 rows are the start-split RETEST -- the same gain from a different starting
        # state. They are not points on this curve and plotting them would draw a vertical pair at
        # one gain that looks like a discontinuity in g.
        if haskey(z, "all_variant") && length(z["all_variant"]) == length(g)
            keepv = Int.(z["all_variant"]) .== 0
            g, m = g[keepv], m[keepv]
        end
        o = sortperm(g); g, m = g[o] ./ geig, m[o]

        excl = coalesce(row[1, ecol], false) === true
        why  = excl ? string(coalesce(row[1, rcol], "")) : ""

        res = abs.(m) .> thr
        # LINEAR x, windowed on this unit's own transition. A log axis over the full 0.6-2.6 ladder
        # labels its ticks 10^0.00, 10^0.25 (unreadable for a quantity whose interesting range is
        # 1.0 to 2.0) and compresses the decision region to a few pixels, so the curve renders as a
        # vertical line.
        gmv = Float64(coalesce(row[1, gm], NaN)) / geig
        gpv = Float64(coalesce(row[1, gp], NaN)) / geig
        # Window on the points the y-clip actually shows, not on the whole ladder: a unit whose
        # onset is at 4.5*g*_eig otherwise gets a panel that is 80% empty axis. g*_eig (x = 1) is
        # pulled in only when it is near the transition, since for the heavy-tailed units it sits
        # far to the left and holding it on screen is what empties the panel.
        vis = findall(x -> abs(x) < 20thr, m)
        xs = isempty(vis) ? g : g[vis]
        isfinite(gmv) && push!(xs, gmv)
        isfinite(gpv) && push!(xs, gpv)
        lo, hi = minimum(xs), maximum(xs)
        lo < 1.3 && (lo = min(lo, 0.97))
        pad = max(0.02 * (hi - lo), 0.015 * hi)
        lo, hi = lo - pad, hi + pad
        # An excluded unit has no onset, so the clause is omitted rather than printed as NaN.
        ttl  = @sprintf("α = %g, r = %d", a, r) *
               (isfinite(gpv) ? @sprintf("   (onset %.2f × g*_eig)", gpv) : "") *
               (excl ? "\n$(get(PRETTY_REASON, why, why))" : "\nkept")
        plt = plot(; xlims = (lo, hi), ylims = (-20thr, 20thr),
                   xlabel = "g / g*_eig", ylabel = "largest Lyapunov exponent",
                   title = ttl, titlefontsize = 9, legend = false,
                   titlefontcolor = excl ? :firebrick : :black)
        hspan!(plt, [-thr, thr]; color = :gray75, alpha = 0.45, lc = nothing, label = "")
        hline!(plt, [0.0]; ls = :dash, color = :gray45, lw = 0.9, label = "")
        for (col, sym) in ((gm, :g_minus), (gp, :g_plus))
            x = Float64(coalesce(row[1, col], NaN))
            isfinite(x) && vline!(plt, [x / geig];
                                  color = sym === :g_minus ? :steelblue : :seagreen,
                                  lw = 1.6, alpha = 0.85, label = "")
        end
        plot!(plt, g, m; lw = 1.3, color = :gray40, alpha = 0.9, label = "")
        any(res)   && scatter!(plt, g[res], m[res]; ms = 4.0, msw = 0.4, mc = C_MLE, label = "")
        any(.!res) && scatter!(plt, g[.!res], m[.!res]; ms = 5.0, msw = 1.4, mc = :white,
                               msc = :gray45, label = "")
        push!(panels, plt)
    end
    isempty(panels) && return plot()

    n = length(panels)
    lay = n <= 2 ? (1, n) : (2, cld(n, 2))
    return plot(panels...; layout = lay, size = (560 * lay[2], 400 * lay[1]),
                plot_title = "The rule on measured curves   (shaded = ±$(thr), unresolved; " *
                             "blue = g_minus, green = g_plus = onset)",
                plot_titlefontsize = 11,
                left_margin = 6Plots.mm, bottom_margin = 5Plots.mm)
end

"""
    pick_curve_examples(units; rule) -> Vector{Tuple}

Four units for `plot_curve_examples`, chosen deterministically and for contrast, not for looks:
a kept Gaussian unit, a kept heavy-tailed one, one excluded for start multistability, and one
excluded by the bisection consistency guard. Each is the unit nearest its group's median ratio, so
the panels are typical of their class rather than extreme.
"""
function pick_curve_examples(units::DataFrame; rule::Symbol = :const)
    ecol = rule === :seboot ? :excluded_seboot : :excluded
    rcol = rule === :seboot ? :exclusion_reason_seboot : :exclusion_reason
    rt   = rule === :seboot ? :ratio_seboot : :ratio
    ex   = coalesce.(units[!, ecol], false) .=== true
    why  = string.(coalesce.(units[!, rcol], ""))

    picks = Tuple[]
    function typical(mask)
        sub = units[mask, :]
        nrow(sub) == 0 && return nothing
        v = Float64.(coalesce.(sub[!, rt], NaN))
        ok = isfinite.(v)
        any(ok) || return (sub.alpha[1], sub.realization[1])
        i = findmin(abs.(v[ok] .- median(v[ok])))[2]
        return (sub.alpha[ok][i], sub.realization[ok][i])
    end
    for mask in (.!ex .& (units.alpha .== maximum(units.alpha)),
                 .!ex .& (units.alpha .== minimum(units.alpha)),
                 ex .& (why .== "start_multistable"),
                 ex .& (why .== "bisect_inconsistent"))
        p = typical(mask)
        p === nothing || p in picks || push!(picks, p)
    end
    return picks
end

"""
    generate_run_figures_v3(run_dir; rule, outdir) -> Vector{String}

All v3 figures and tables for one finished run, from `units.csv` plus the saved probe curves.
Nothing is re-simulated. Call once per rule; `:const` writes `figures/`, `:seboot` writes
`figures_seboot/`, both from the same `units.csv`.
"""
function generate_run_figures_v3(run_dir::String; rule::Symbol = :const,
                                 outdir::String = joinpath(run_dir,
                                     rule === :seboot ? "figures_seboot" : "figures"))
    mkpath(outdir)
    units = CSV.read(joinpath(run_dir, "units.csv"), DataFrame)
    k = kept(units; rule = rule)
    thr = hasproperty(units, :mle_threshold) ? Float64(first(units.mle_threshold)) : 1e-3

    summary = summarize_gains(k)
    excl    = exclusion_table(units; rule = rule)
    wp      = window_prevalence(units; rule = rule)          # UNFILTERED, on purpose
    cens    = censor_aware_median(units, rule === :seboot ? :ratio_seboot : :ratio; rule = rule)

    sfx = rule === :seboot ? "_seboot" : ""
    CSV.write(joinpath(run_dir, "summary$sfx.csv"), summary)
    CSV.write(joinpath(run_dir, "exclusions$sfx.csv"), excl)
    CSV.write(joinpath(run_dir, "window_prevalence$sfx.csv"), wp)
    CSV.write(joinpath(run_dir, "censor_aware$sfx.csv"), cens)

    written = String[]
    save(name, plt) = (f = joinpath(outdir, name); savefig(plt, f); push!(written, f))
    ttl = "$(nrow(k)) of $(nrow(units)) units kept"

    for st in (:median, :mean)
        save("critical_gains_$(st).png",
             plot_critical_gains(summary; stat = st, rule = rule,
                                 title = "Critical gain vs α  ($ttl, $st)"))
        save("delta_$(st).png", plot_delta(summary; stat = st, rule = rule))
    end
    save("exclusions.png", plot_exclusions(excl))
    save("transition_window.png", plot_transition_window(units; rule = rule))
    save("window_prevalence.png",
         plot_window_prevalence(wp; rule = rule,
                                ref = v2_window_prevalence(V2_UNITS_CSV_DEFAULT)))

    # Chosen from the FULL frame: the kept frame by construction holds no excluded unit to
    # contrast with, and the contrast is the point of the figure.
    picks = pick_curve_examples(units; rule = rule)
    isempty(picks) || save("mle_curve_examples.png",
                           plot_curve_examples(run_dir, units, picks; thr = thr, rule = rule))
    return written
end
