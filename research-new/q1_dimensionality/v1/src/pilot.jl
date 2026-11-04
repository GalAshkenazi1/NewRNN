# pilot.jl — measure the autocorrelation time before committing to a sweep.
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

isdefined(@__MODULE__, :Q1Config) || include(joinpath(@__DIR__, "q1.jl"))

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
    println("\npilot: stride=1, $(pilot_record) samples, N=$(cfg.N), sigma=$(cfg.sigma)")
    println(rpad("alpha", 7), rpad("r", 4), rpad("rung", 9), rpad("g", 10),
            rpad("tau_med", 10), rpad("T_eff", 11), rpad("mean|x|", 10), "max|x|")

    for a in cfg.alphas, r in 1:n_real, gi in (i_eig, i_mle)
        haskey(lm, (a, r)) || continue
        e = lm[(a, r)]
        gs, us, rg, lab = gain_ladder(cfg, e.g_eig, e.g_mle)
        g = gs[gi]

        rnn = draw_W0(cfg, a, e.seed)
        set_gain!(rnn, g)
        reset_state!(rnn)
        run_simulation!(rnn, cfg.warmup_T + pilot_record, Quenched();
                        inputs   = make_white_noise_input(cfg.N, cfg.sigma),
                        warmup_T = cfg.warmup_T,
                        recorder = strided_recorder(X, 1))

        prng  = MersenneTwister(hash((e.seed, :probe)) % typemax(Int32))
        probe = randperm(prng, cfg.N)[1:min(cfg.tau_n_probe, cfg.N)]
        te    = estimate_T_eff(view(X, probe, :))
        ma, xa = mean(abs, X), maximum(abs, X)

        push!(rows, (; alpha = a, realization = r, rung = rg[gi], g,
                     tau_median = te.tau_median, T_eff = te.T_eff, mean_abs = ma, max_abs = xa))
        println(rpad(a, 7), rpad(r, 4), rpad(rg[gi], 9), rpad(round(g; digits = 5), 10),
                rpad(round(te.tau_median; digits = 2), 10),
                rpad(round(te.T_eff; digits = 1), 11),
                rpad(round(ma; digits = 4), 10), round(xa; digits = 4))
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

    # Saturation / collapse, the two ways a single fixed sigma can be wrong.
    println("\nsigma check:  mean|x| in [", round(minimum(df.mean_abs); digits = 4), ", ",
            round(maximum(df.mean_abs); digits = 4), "]   max|x| = ",
            round(maximum(df.max_abs); digits = 4))
    maximum(df.max_abs) > 0.95 && @warn "tanh is saturating; consider a smaller sigma"
    minimum(df.mean_abs) < 1e-4 && @warn "near-collapse at some rung; consider a larger sigma"

    return df
end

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
