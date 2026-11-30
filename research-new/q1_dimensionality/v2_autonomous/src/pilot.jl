# pilot.jl — find out WHERE AN AUTONOMOUS NETWORK STILL HAS ACTIVITY, before committing to a sweep.
#
# v1's pilot answered one question -- what recording `stride` does the autocorrelation time demand
# -- and probed only the two landmark rungs, because a driven network produces measurable activity
# at every gain. An autonomous one does not: below chaos onset it relaxes to the origin, and near
# the marginal plateau it relaxes slowly enough that a recording window can still look busy while
# the trajectory is really a decaying transient. So this pilot probes EVERY rung and reports, per
# rung: mean|x|, the smallest per-neuron variance (how close to compute_pr_split_block's
# var_tol = 1e-8 collapse line), and drift_var_ratio (late-half variance over early-half; ~1 means
# stationary, << 1 means still decaying and any D measured there describes the transient).
#
# Run this BEFORE the sweep and read the table. It costs minutes and decides what the figure can
# honestly show.
#
# The one parameter that cannot be chosen in advance is the recording `stride`. Near criticality
# the integrated autocorrelation time `tau` grows (critical slowing down), so consecutive samples
# stop being independent exactly in the regime of interest -- and `tau` is what sets both how long
# to simulate and how many samples are worth keeping.
#
# The pilot records at **stride = 1** (anything coarser cannot resolve an autocorrelation shorter
# than the stride itself), measures `tau` at the two landmark gains for a couple of realizations
# per alpha, and reports the stride and total length that the worst case implies. It then times a
# full metric pass at the target size, so the sweep gets a measured ETA rather than an estimate.

isdefined(@__MODULE__, :Q1Config) || include(joinpath(@__DIR__, "q1auto.jl"))

"""
    landmark_gain_indices(cfg) -> (i_eig, i_mle)

Positions of the two landmark rungs in the ladder, found by label rather than hardcoded, so the
pilot keeps working if the ladder is reconfigured.
"""
function landmark_gain_indices(cfg::Q1Config)
    _, _, rg, _ = gain_ladder(cfg, 1.0, 2.0)   # dummy landmarks: only the layout matters
    return findfirst(==("g_eig"), rg), findfirst(==("g_mle"), rg)
end

"""
    run_pilot(cfg; n_real=2, pilot_record=5000) -> DataFrame

Measure `tau` at the landmark gains and report the sampling parameters it implies.

Records with `stride = 1` over `pilot_record` steps. Nothing is written to disk; the table is
printed and returned.
"""
function run_pilot(cfg::Q1Config; n_real::Int = 2, pilot_record::Int = 5000)
    validate(cfg)
    lm = load_landmarks(cfg)
    i_eig, i_mle = landmark_gain_indices(cfg)
    rows = NamedTuple[]

    X = Matrix{Float64}(undef, cfg.N, pilot_record)
    println("\npilot: stride=1, $(pilot_record) samples, N=$(cfg.N), ",
            cfg.autonomous ? "AUTONOMOUS (x0_scale=$(cfg.x0_scale))" : "sigma=$(cfg.sigma)",
            cfg.autonomous ? "  -- every rung probed" : "  -- landmark rungs only")
    println(rpad("alpha", 7), rpad("r", 4), rpad("rung", 11), rpad("g", 10),
            rpad("tau_med", 9), rpad("min_var", 11), rpad("drift", 11),
            rpad("mean|x|", 10), "PR(cov,sb)")

    rungs = cfg.autonomous ? (1:n_gains(cfg)) : (i_eig, i_mle)
    for a in cfg.alphas, r in 1:n_real, gi in rungs
        haskey(lm, (a, r)) || continue
        e = lm[(a, r)]
        gs, us, rg, lab = gain_ladder(cfg, e.g_eig, e.g_mle)
        g = gs[gi]

        rnn = draw_W0(cfg, a, e.seed)
        set_gain!(rnn, g)
        if cfg.autonomous
            reset_state!(rnn, autonomous_x0(cfg, e.seed))
            run_simulation!(rnn, cfg.warmup_T + pilot_record, Quenched();
                            inputs   = nothing,
                            warmup_T = cfg.warmup_T,
                            recorder = strided_recorder(X, 1))
        else
            reset_state!(rnn)
            run_simulation!(rnn, cfg.warmup_T + pilot_record, Quenched();
                            inputs   = make_white_noise_input(cfg.N, cfg.sigma),
                            warmup_T = cfg.warmup_T,
                            recorder = strided_recorder(X, 1))
        end

        prng  = MersenneTwister(hash((e.seed, :probe)) % typemax(Int32))
        probe = randperm(prng, cfg.N)[1:min(cfg.tau_n_probe, cfg.N)]
        te    = estimate_T_eff(view(X, probe, :))
        ma, xa = mean(abs, X), maximum(abs, X)
        halfT   = div(size(X, 2), 2)
        v_early = mean(var(view(X, :, 1:halfT), dims = 2))
        v_late  = mean(var(view(X, :, (halfT + 1):size(X, 2)), dims = 2))
        drift   = v_early > 0 ? v_late / v_early : NaN
        mnv     = minimum(var(X, dims = 2))
        # The actual pass/fail: would the primary metric return a number here at all?
        sb      = compute_pr_split_block(X; gap = cfg.pr_gap, kind = :cov,
                                         n_pairs = cfg.pr_n_pairs)

        push!(rows, (; alpha = a, realization = r, gain_index = gi, rung = rg[gi],
                     label = lab[gi], g,
                     tau_median = te.tau_median, T_eff = te.T_eff, mean_abs = ma, max_abs = xa,
                     min_var = mnv, drift_var_ratio = drift,
                     collapsed = sb.collapsed, pr_cov_sb = sb.pr))
        println(rpad(a, 7), rpad(r, 4), rpad(lab[gi], 11), rpad(round(g; digits = 5), 10),
                rpad(round(te.tau_median; digits = 2), 9),
                rpad(_fmt_e(mnv), 11), rpad(_fmt_e(drift), 11),
                rpad(round(ma; digits = 4), 10),
                sb.collapsed ? "COLLAPSED" : string(round(sb.pr; digits = 1)))
    end

    df = DataFrame(rows)
    taus = [t for t in df.tau_median if isfinite(t)]
    if isempty(taus)
        @warn "no finite tau measured; cannot recommend a stride"
        return df
    end

    tau_max = maximum(taus)
    tau_p90 = quantile(taus, 0.9)
    rec_stride = max(1, ceil(Int, tau_p90 / 2))
    println("\ntau: median $(round(median(taus); digits=2))  p90 $(round(tau_p90; digits=2))  max $(round(tau_max; digits=2))")
    println("stride from p90: $(rec_stride)   (max would give $(max(1, ceil(Int, tau_max / 2))))")
    println("NOTE: tau is not the decisive test. estimate_T_eff truncates at the first non-positive")
    println("      autocorrelation, so an oscillatory decorrelation reports tau = 1 regardless of how")
    println("      long memory really lasts, and a single slow unit drags the max. What actually")
    println("      matters is whether the METRICS move with the stride -- measured separately, PR is")
    println("      unchanged to 3 s.f. from T=20000 down to T=1000, which is why the sweep uses stride=1.")
    println("  with --n-record $(cfg.n_record): total_T = ",
            cfg.warmup_T + rec_stride * cfg.n_record, " steps/unit")
    println("  split-block half-block h = ",
            div(div(cfg.n_record, cfg.pr_n_pairs) - cfg.pr_gap, 2),
            " samples vs M_max = ", maximum(cfg.m_values),
            maximum(cfg.m_values) > div(div(cfg.n_record, cfg.pr_n_pairs) - cfg.pr_gap, 2) ?
            "  <-- h < M_max: PR variance will be high at the largest M" : "  (h > M_max, good)")

    report_autonomous_viability(df, cfg)
    return df
end

"""
    report_autonomous_viability(df, cfg) -> nothing

Per-rung verdict: does an autonomous network still have measurable, STATIONARY activity here?

This replaces v1's sigma check, which asked the two ways a fixed drive amplitude can be wrong
(saturated / collapsed). With no drive there is no amplitude to tune, and the question becomes
which part of the gain ladder yields a measurement at all. Three outcomes per rung:

- **dead** -- `compute_pr_split_block` collapsed. Expected below `g*_eig`; the rung is kept in the
  sweep anyway, because where the measurement stops existing is itself the result.
- **transient** -- a finite PR, but `drift_var_ratio` outside [0.5, 2]: the trajectory is still
  relaxing, so the number describes the decay, not an attractor. Both the split-block PR
  (`participation.jl:157`) and SVCA's interleaved time split assume stationarity, so these must be
  quoted as transient or not quoted.
- **ok** -- finite and stationary.
"""
function report_autonomous_viability(df::DataFrame, cfg::Q1Config)
    cfg.autonomous || return nothing
    println("\nper-rung viability (median over the probed realizations):")
    println(rpad("rung", 12), rpad("g (median)", 12), rpad("min_var", 11), rpad("drift", 10),
            rpad("PR(cov,sb)", 12), "verdict")
    for grp in groupby(sort(df, :gain_index), [:gain_index])
        lab  = first(grp.label)
        mnv  = median(grp.min_var)
        dr   = median(skipmissing(grp.drift_var_ratio))
        dead = all(grp.collapsed)
        prs  = [p for p in grp.pr_cov_sb if p isa Real && isfinite(p)]
        pr   = isempty(prs) ? NaN : median(prs)
        verdict = dead                      ? "DEAD (no autonomous activity)" :
                  !(0.5 <= dr <= 2.0)       ? "TRANSIENT (still relaxing)" :
                  any(grp.collapsed)        ? "MIXED (some realizations dead)" : "ok"
        println(rpad(lab, 12), rpad(round(median(grp.g); digits = 4), 12),
                rpad(_fmt_e(mnv), 11), rpad(_fmt_e(dr), 10),
                rpad(isnan(pr) ? "-" : string(round(pr; digits = 1)), 12), verdict)
    end
    n_dead = length(unique(df[df.collapsed, :gain_index]))
    println("\n", n_dead, " of ", n_gains(cfg), " rungs have at least one dead realization.")
    println("A dead rung is EXPECTED below g*_eig and is kept in the sweep on purpose.")
    return nothing
end

_fmt_e(x) = x isa Real && isfinite(x) ? (abs(x) < 1e-3 || abs(x) > 1e4 ?
             string(round(x; sigdigits = 2)) : string(round(x; digits = 4))) : "-"

"""
    time_one_unit(cfg; alpha, r, gi) -> NamedTuple

Time a single full unit (simulation plus every (M, repeat) metric) at the configured size, and
print the implied sweep ETA. Run this after `run_pilot` has fixed the stride.
"""
function time_one_unit(cfg::Q1Config; alpha::Float64 = first(cfg.alphas), r::Int = 1,
                       gi::Int = landmark_gain_indices(cfg)[2])
    validate(cfg)
    lm = load_landmarks(cfg)
    X  = Matrix{Float64}(undef, cfg.N, cfg.n_record)
    Xp = Matrix{Float64}(undef, cfg.N, cfg.n_record)
    t = @elapsed rows, unit = run_unit(cfg, alpha, r, gi, lm, X, Xp)
    n_units = length(cfg.alphas) * cfg.n_realizations * n_gains(cfg)
    println("\none unit (alpha=$alpha, r=$r, rung=$(unit.label)): ",
            round(t; digits = 1), " s  (sim ", unit.t_sim, " s, metrics ", unit.t_metrics, " s)")
    println("  rows produced: ", length(rows))
    println("  $(n_units) units on $(Threads.nthreads()) threads => ",
            round(n_units * t / Threads.nthreads() / 3600; digits = 2),
            " h  (perfect scaling; real parallelism is lower)")
    return (; t, unit, n_rows = length(rows))
end
