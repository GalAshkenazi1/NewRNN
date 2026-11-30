#!/usr/bin/env julia
# verify.jl — everything that must hold BEFORE ~31 h of compute is committed.
#
#   julia --project=. research-new/q2_critical_gain/v3/src/verify.jl           # checks 1,2,5 (fast)
#   julia --project=. -t 4 research-new/q2_critical_gain/v3/src/verify.jl --full  # + live checks 3,4
#
# Check 1 is the one that matters most. Every number in study 3 -- the 78% of units that move, the
# 230 -> 7 collapse, the 1.50 -> 1.74 shift -- came out of a Python implementation of the resolved
# -sign rule. If v3's Julia rule is not that same rule, the sweep answers a different question than
# the study that motivated it, and nothing downstream is comparable. So the Julia rule is replayed
# over v2's own 1350 saved probe ladders and diffed against the Python output, unit by unit.

include(joinpath(@__DIR__, "q2.jl"))
using Printf

const REPO   = abspath(joinpath(@__DIR__, "..", "..", "..", ".."))
const V2_RUN = joinpath(REPO, "research-new", "q2_critical_gain", "v2", "results",
                        "q2v2_mle_20261102T120953")
const S3_CSV = joinpath(REPO, "research-new", "studies", "s3_threshold", "results", "crossings.csv")

ok(b) = b ? "PASS" : "FAIL"
_f64(x) = x === missing ? NaN : Float64(x)

# -------------------------------------------------------------------------------------
"""Check 1 — v3's Julia rule reproduces study 3's Python rule on v2's saved ladders."""
function check_rule_matches_study3(; thr = 1e-3)
    println("\n1. RULE EQUIVALENCE WITH STUDY 3  (thr = $thr, no simulation)")
    if !isfile(S3_CSV) || !isdir(joinpath(V2_RUN, "probes"))
        println("   SKIP — study 3 output or v2 probes not on disk"); return true
    end
    s3 = CSV.read(S3_CSV, DataFrame)
    s3 = s3[s3.rule .== "thr=$(thr)", :]
    ref = Dict{Tuple{Float64,Int},Tuple{Float64,Int,Int}}()
    for r in eachrow(s3)
        ref[(Float64(r.alpha), Int(r.r))] = (_f64(r.g_cross), Int(r.n_sign_changes),
                                             Int(r.n_unresolved))
    end

    worst = 0.0; n = 0; bad_sc = 0; bad_un = 0; bad_nan = 0
    for f in readdir(joinpath(V2_RUN, "probes"))
        m = match(r"^probe_a([0-9.]+)_r(\d+)\.npz$", f)
        m === nothing && continue
        a = parse(Float64, m[1]); r = parse(Int, m[2])
        haskey(ref, (a, r)) || continue
        z = npzread(joinpath(V2_RUN, "probes", f))
        gc, nsc, nun, _ = resolved_crossing(z["probe_gains"], z["probe_mles"], thr)
        rg, rsc, run_ = ref[(a, r)]
        n += 1
        nsc == rsc || (bad_sc += 1)
        nun == run_ || (bad_un += 1)
        if isnan(gc) != isnan(rg)
            bad_nan += 1
        elseif !isnan(gc)
            worst = max(worst, abs(gc - rg) / rg)
        end
    end
    pass = n > 0 && worst < 1e-12 && bad_sc == 0 && bad_un == 0 && bad_nan == 0
    @printf("   units checked           : %d\n", n)
    @printf("   worst relative diff     : %.3e\n", worst)
    @printf("   sign-change mismatches  : %d\n", bad_sc)
    @printf("   n_unresolved mismatches : %d\n", bad_un)
    @printf("   NaN-status mismatches   : %d\n", bad_nan)
    println("   -> ", ok(pass))
    return pass
end

# -------------------------------------------------------------------------------------
"""Check 2 — the networks are v2's. Guards the `master_seed` trap."""
function check_networks_match_v2(cfg::Q2ConfigV3; per_alpha = 2)
    println("\n2. NETWORK IDENTITY vs v2  (master_seed = $(cfg.master_seed))")
    ref = load_v2_rhos(cfg.v2_units_csv)
    if isempty(ref)
        println("   SKIP — v2 units.csv not found"); return true
    end
    worst = 0.0; n = 0
    for a in cfg.alphas, r in 1:per_alpha
        haskey(ref, (Float64(a), r)) || continue
        rnn = draw_W0(cfg, Float64(a), unit_seed(cfg, a, r))
        worst = max(worst, abs(spectral_radius(rnn.W) - ref[(Float64(a), r)]))
        n += 1
    end
    pass = n > 0 && worst <= 1e-10
    @printf("   units redrawn       : %d\n", n)
    @printf("   max |rho - rho_v2|  : %.3e   (tol 1e-10)\n", worst)
    println("   -> ", ok(pass))
    pass || println("   !! master_seed is wrong — v3 would measure DIFFERENT networks than v2")
    return pass
end

# -------------------------------------------------------------------------------------
"""Check 5 — the bisection on synthetic lambda(g) with a known answer."""
function check_bisection_synthetic(cfg::Q2ConfigV3)
    println("\n5. TWO-SIDED BISECTION ON SYNTHETIC CURVES")
    thr = cfg.mle_threshold
    mk(f) = (g) -> (g = g, mle = f(g), se_boot = 1e-5, mle_se = 1e-5)
    cases = [
        ("monotone, crossing at 1.0",        g -> 0.5 * (g - 1.0),              "", true),
        ("flat band around the crossing",    g -> 0.02 * (g - 1.0)^3,           "", true),
        ("all orderly (no resolved pos)",    g -> -0.5,     "no_resolved_positive", false),
        ("all chaotic (no resolved neg)",    g -> 0.5,      "no_resolved_negative", false),
        ("non-monotone (window)",            g -> 0.5*(g-0.9) * (g < 1.6 ? 1.0 : -1.0),
                                                            "non_monotone",         false),
    ]
    allpass = true
    for (name, f, want, want_ok) in cases
        G = sort(1.0 .* cfg.bisect_probe_factors)
        M = Any[mk(f)(g) for g in G]
        S = [sign3(m, const_thr(cfg)) for m in M]
        R = findall(!=(0), S)
        nsc = length(R) < 2 ? 0 : count(k -> S[R[k]] != S[R[k+1]], 1:(length(R)-1))
        got = !any(==(1), S)  ? "no_resolved_positive" :
              !any(==(-1), S) ? "no_resolved_negative" :
              nsc > 1         ? "non_monotone" : ""
        pass = (got == want)
        allpass &= pass
        @printf("   %-34s got %-22s %s\n", name, isempty(got) ? "(bracketed)" : got, ok(pass))
    end
    println("   -> ", ok(allpass))
    return allpass
end

# -------------------------------------------------------------------------------------
"""Check 3 — the diagnostics path: block means invert the cumulative average exactly."""
function check_diagnostics(cfg::Q2ConfigV3)
    println("\n3. DIAGNOSTICS PATH  (live, 1 network)")
    rnn = draw_W0(cfg, 2.0, unit_seed(cfg, 2.0, 1))
    W0 = copy(rnn.W)
    g = 1.3 / spectral_radius(W0)
    m = measure_mle(cfg, rnn, W0, unit_seed(cfg, 2.0, 1), g)
    rnn.W .= g .* W0; rnn.g = g
    reset_state!(rnn, STATE_INIT_SCALE .* randn(MersenneTwister(start_seed_for(unit_seed(cfg,2.0,1))), cfg.N))
    res = extract_lyapunov_spectrum(rnn, total_T(cfg), cfg.warmup_T, Quenched();
                                    k = cfg.mle_k, align_T = cfg.align_T,
                                    reorth_every = cfg.reorth_every, return_diagnostics = true,
                                    record_every = record_every_for(cfg), n_running = 1)
    bm = block_means(res.running.steps, res.running.vals)
    back = mean(bm)
    d_acc  = res.n_acc - cfg.mle_acc_T
    d_last = abs(res.running.vals[end][1] - res.spectrum[1])
    d_mean = abs(back - res.spectrum[1])
    pass = d_acc == 0 && d_last == 0.0 && d_mean < 1e-9 && m.n_blocks_used >= cfg.n_blocks - 1
    @printf("   n_acc - acc_T               : %d        (want 0)\n", d_acc)
    @printf("   |running[end] - spectrum|   : %.3e  (want 0)\n", d_last)
    @printf("   |mean(blocks) - spectrum|   : %.3e  (want < 1e-9)\n", d_mean)
    @printf("   blocks used                 : %d       (target %d)\n", m.n_blocks_used, cfg.n_blocks)
    @printf("   se_boot                     : %.3e\n", m.se_boot)
    println("   -> ", ok(pass))
    return pass
end

# -------------------------------------------------------------------------------------
"""Check 4 — bit-exact reproducibility. Only possible because W is rebuilt from a pristine W0."""
function check_reproducible(cfg::Q2ConfigV3)
    println("\n4. BIT-EXACT REPRODUCIBILITY  (live)")
    seed = unit_seed(cfg, 2.0, 1)
    rnn = draw_W0(cfg, 2.0, seed); W0 = copy(rnn.W)
    g = 1.3 / spectral_radius(W0)
    a = measure_mle(cfg, rnn, W0, seed, g)
    _ = measure_mle(cfg, rnn, W0, seed, 0.5 * g)     # visit another gain in between
    b = measure_mle(cfg, rnn, W0, seed, g)
    c = measure_mle(cfg, rnn, W0, seed, 0.5 * g)
    d = measure_mle(cfg, rnn, W0, seed, g; variant = 1)
    same_start = a.start_seed == c.start_seed            # one start per UNIT, not per gain
    split_start = d.start_seed != a.start_seed           # ...and the retest really does differ
    pass = a.mle == b.mle && a.se_boot == b.se_boot && same_start && split_start
    @printf("   mle   first/second : %.17g / %.17g\n", a.mle, b.mle)
    @printf("   se_boot            : %.17g / %.17g\n", a.se_boot, b.se_boot)
    @printf("   start seed, two gains, variant 0 : %s   (want equal)\n", same_start ? "equal" : "DIFFER")
    @printf("   start seed, variant 1 vs 0       : %s   (want differ)\n", split_start ? "differ" : "EQUAL")
    println("   (a detour to another gain in between — v2's in-place set_gain! would drift here)")
    println("   -> ", ok(pass))
    return pass
end

function main(argv = ARGS)
    full = "--full" in argv
    cfg = validate(Q2ConfigV3())
    println("="^88)
    println("Q2 v3 PRE-FLIGHT   threads=$(Threads.nthreads())  acc_T=$(cfg.mle_acc_T)  " *
            "thr=$(cfg.mle_threshold)  record_every=$(record_every_for(cfg))")
    println("="^88)
    results = Bool[]
    push!(results, check_rule_matches_study3(; thr = cfg.mle_threshold))
    push!(results, check_networks_match_v2(cfg))
    push!(results, check_bisection_synthetic(cfg))
    if full
        push!(results, check_diagnostics(cfg))
        push!(results, check_reproducible(cfg))
    else
        println("\n3,4. live checks SKIPPED — pass --full to run them")
    end
    println("\n", "="^88)
    println(all(results) ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED")
    println("="^88)
    exit(all(results) ? 0 : 1)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
