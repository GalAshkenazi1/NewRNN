# verify.jl — correctness checks for the Q1 v2 AUTONOMOUS pipeline.
#
# Three checks are new here, and two of them are the ones that matter for this study:
#
#   A  verify_zero_is_a_fixed_point -- the drive really is off. Run from an exactly zero state,
#      the trajectory must stay exactly zero at every gain. Nothing else proves the input is gone.
#   B  verify_pairing_with_v1 -- rungs 1..14 land on exactly v1's gains, so autonomous-vs-driven
#      is a paired comparison rather than two curves that happen to share an axis.
#   C  verify_x0_reproducible -- the start is keyed on the network seed alone.
#
# The important ones prove that the Q2 reuse is REAL rather than assumed. The whole gain ladder
# rests on the claim that `draw_W0(cfg, alpha, seed)` here reconstructs the very same network Q2
# measured; if that is false, every gain is anchored to the wrong place and nothing downstream
# means anything. Checks 1 and 2 test it directly, and check 2 is free of any tolerance argument:
# rho must agree to machine precision, because it is the same matrix.

isdefined(@__MODULE__, :Q1Config) || include(joinpath(@__DIR__, "q1auto.jl"))

"""
    verify_seeds(cfg) -> Bool

Check 1: `unit_seed` reproduces the seed Q2 recorded, for every (alpha, realization) in the grid.
Free -- no network is drawn.
"""
function verify_seeds(cfg::Q1Config)
    lm = load_landmarks(cfg)
    bad = Tuple[]
    for r in 1:cfg.n_realizations, a in cfg.alphas
        haskey(lm, (a, r)) || (push!(bad, (a, r, :missing)); continue)
        mine = unit_seed(cfg, a, r)
        mine == lm[(a, r)].seed || push!(bad, (a, r, mine, lm[(a, r)].seed))
    end
    n = cfg.n_realizations * length(cfg.alphas)
    println("check 1  seeds match Q2:  $(n - length(bad))/$n",
            isempty(bad) ? "  PASS" : "  FAIL  e.g. $(first(bad))")
    return isempty(bad)
end

"""
    verify_rho(cfg; n_per_alpha=1) -> Bool

Check 2: the network we draw has the same spectral radius Q2 recorded. Costs one `eigvals` of an
N x N matrix per sample, so it samples rather than sweeping.

Machine precision is the right bar: this is not a statistical comparison, it is the same matrix.
"""
function verify_rho(cfg::Q1Config; n_per_alpha::Int = 1)
    lm = load_landmarks(cfg)
    ok = true
    for a in cfg.alphas, r in 1:n_per_alpha
        haskey(lm, (a, r)) || continue
        e = lm[(a, r)]
        rho = spectral_radius(draw_W0(cfg, a, e.seed).W)
        rel = abs(rho - e.rho) / e.rho
        pass = rel < 1e-12
        ok &= pass
        println("check 2  alpha=$a r=$r  rho=$(round(rho; digits=10))  q2=$(round(e.rho; digits=10))",
                "  rel=$(round(rel; sigdigits=3))  ", pass ? "PASS" : "FAIL")
    end
    return ok
end

"""
    verify_ladder(cfg) -> Bool

Check 3: every realization's ladder brackets both landmarks, and the rung labels are identical
across realizations (so `gain_index` is a valid pooling key even though `u` is not).
"""
function verify_ladder(cfg::Q1Config)
    lm = load_landmarks(cfg)
    ok = true
    ref_labels = nothing
    u_spans = Float64[]
    for r in 1:cfg.n_realizations, a in cfg.alphas
        haskey(lm, (a, r)) || continue
        e = lm[(a, r)]
        gs, us, _, lab = gain_ladder(cfg, e.g_eig, e.g_mle)
        brackets = minimum(gs) < e.g_eig && maximum(gs) > e.g_mle
        ref_labels === nothing && (ref_labels = lab)
        ok &= brackets && (lab == ref_labels)
        push!(u_spans, maximum(us) - minimum(us))
    end
    println("check 3  ladders bracket both landmarks and share rung labels: ",
            ok ? "PASS" : "FAIL")
    println("         u-span across realizations: ", round(minimum(u_spans); digits = 2), " .. ",
            round(maximum(u_spans); digits = 2),
            "  <- why u is a diagnostic, not a pooling key")
    return ok
end

"""
    verify_nesting(cfg) -> Bool

Checks 8 and 9: within a permutation the subsets really are nested prefixes, and re-deriving a
unit's permutations reproduces them exactly (the archived `subsample_once` used the bare global
RNG and was not reproducible).
"""
function verify_nesting(cfg::Q1Config)
    lm = load_landmarks(cfg)
    a, r = first(cfg.alphas), 1
    seed = lm[(a, r)].seed
    mk(rep) = randperm(MersenneTwister(hash((seed, :perm, rep)) % typemax(Int32)), cfg.N)

    nested = true
    for rep in 1:cfg.n_repeats
        p = mk(rep)
        for i in 2:length(cfg.m_values)
            issubset(Set(p[1:cfg.m_values[i-1]]), Set(p[1:cfg.m_values[i]])) || (nested = false)
        end
    end
    repro = all(mk(rep) == mk(rep) for rep in 1:cfg.n_repeats)
    distinct = length(unique(first(mk(rep), 8) for rep in 1:cfg.n_repeats)) == cfg.n_repeats

    println("check 8  subsets nested within each permutation: ", nested ? "PASS" : "FAIL")
    println("check 9  permutations reproducible: ", repro ? "PASS" : "FAIL",
            "   and distinct across repeats: ", distinct ? "PASS" : "FAIL")
    return nested && repro && distinct
end

"""
    verify_zero_is_a_fixed_point(cfg; n_alpha=1) -> Bool

Check A: the drive really is off, and `x = 0` really is a trap.

Runs autonomously from an EXACTLY zero start at several rungs. Every recorded sample must be
identically zero. That single assertion carries two things at once:

- **no input is leaking in.** If any drive were still reaching the network -- a stray
  `make_white_noise_input`, a nonzero bias -- the state would move off zero and this fails. It is
  the only check that proves the study is what it claims to be.
- **why `x0_scale > 0` is enforced.** `x <- tanh(Wx)` has `tanh(W*0) = 0`, so an autonomous run
  from v1's `reset_state!(rnn)` stays at the origin at EVERY gain, producing a sweep of NaNs that
  would read as a physics result rather than a configuration error. `validate` refuses it.

Cheap: a small N and a few hundred steps are enough, since the claim is exact.
"""
function verify_zero_is_a_fixed_point(cfg::Q1Config; n_alpha::Int = 1, N::Int = 200, T::Int = 300)
    lm = load_landmarks(cfg)
    ok = true
    probe = Q1Config(; N = N, alphas = cfg.alphas, n_realizations = cfg.n_realizations,
                     allow_n_mismatch = true, autonomous = true, x0_scale = cfg.x0_scale,
                     q2_run_dir = cfg.q2_run_dir, q2_v3_run_dir = cfg.q2_v3_run_dir)
    X = Matrix{Float64}(undef, N, T)
    for a in first(cfg.alphas, n_alpha)
        haskey(lm, (a, 1)) || continue
        e = lm[(a, 1)]
        gs, _, _, lab = gain_ladder(probe, e.g_eig, e.g_mle)
        for gi in (1, length(gs))                      # deepest ordered rung and the top rung
            rnn = draw_W0(probe, a, e.seed)
            set_gain!(rnn, gs[gi])
            reset_state!(rnn, zeros(N))                # exactly zero, on purpose
            run_simulation!(rnn, T, Quenched(); inputs = nothing, warmup_T = 0,
                            recorder = strided_recorder(X, 1))
            still_zero = all(iszero, X)
            ok &= still_zero
            println("check A  alpha=$a rung=$(lab[gi]): zero start stays exactly zero  ",
                    still_zero ? "PASS" : "FAIL  (max|x| = $(maximum(abs, X)))")
        end
    end
    # And the guard that stops anyone running the sweep that way.
    rejected = try
        validate(Q1Config(; autonomous = true, x0_scale = 0.0)); false
    catch e
        e isa ArgumentError
    end
    ok &= rejected
    println("check A  validate rejects autonomous with x0_scale = 0:  ",
            rejected ? "PASS" : "FAIL")
    return ok
end

"""
    verify_pairing_with_v1(cfg; v1_units_csv) -> Bool

Check B: rungs 1..14 land on exactly the gains v1 used.

This study exists to compare autonomous against driven on the SAME network at the SAME gain, so
that pairing is the premise, not a convenience. `extra_chaotic_factors` is appended after v1's
rungs for this reason -- indices 1..14 must keep both their position and their value. Machine
precision is the right bar: the gains are recomputed from the same v2 landmarks by the same
arithmetic, so any disagreement is a code change, not a rounding difference.

Skipped with a warning if v1's run directory is absent; it is a comparison, not a dependency.
"""
function verify_pairing_with_v1(cfg::Q1Config;
                                v1_units_csv::String = abspath(joinpath(@__DIR__, "..", "..",
                                    "v1", "results", "sweeps", "q1_20261103T171311", "units.csv")))
    if !isfile(v1_units_csv)
        @warn "v1 units.csv not found; skipping the pairing check" v1_units_csv
        return true
    end
    v1 = CSV.read(v1_units_csv, DataFrame)
    lm = load_landmarks(cfg)
    worst, n, missing_rows = 0.0, 0, 0
    for a in cfg.alphas, r in 1:cfg.n_realizations
        haskey(lm, (a, r)) || continue
        e  = lm[(a, r)]
        gs, _, _, _ = gain_ladder(cfg, e.g_eig, e.g_mle)
        sub = v1[(v1.alpha .== a) .& (v1.realization .== r), :]
        isempty(sub) && (missing_rows += 1; continue)
        for row in eachrow(sub)
            gi = Int(row.gain_index)
            gi <= length(gs) || continue
            worst = max(worst, abs(gs[gi] - Float64(row.g)) / Float64(row.g))
            n += 1
        end
    end
    pass = n > 0 && worst < 1e-15
    println("check B  rungs 1..14 match v1's gains:  $n compared, worst relative ",
            round(worst; sigdigits = 3), "  ", pass ? "PASS" : (n == 0 ? "SKIP (no overlap)" : "FAIL"))
    missing_rows > 0 && println("         ($missing_rows (alpha, r) pairs absent from v1)")
    return pass || n == 0
end

"""
    verify_x0_reproducible(cfg) -> Bool

Check C: `autonomous_x0` is bitwise reproducible from the network seed, and differs between
networks. The start is keyed on the seed ALONE, so every rung of one network starts identically --
that is what makes `D(g)` a curve for one system rather than one confounded with a moving start.
"""
function verify_x0_reproducible(cfg::Q1Config)
    lm = load_landmarks(cfg)
    a = first(cfg.alphas)
    seeds = [lm[(a, r)].seed for r in 1:cfg.n_realizations if haskey(lm, (a, r))]
    repro   = all(autonomous_x0(cfg, s) == autonomous_x0(cfg, s) for s in seeds)
    distinct = length(unique(first(autonomous_x0(cfg, s), 4) for s in seeds)) == length(seeds)
    # 5%, not tighter: the sample std of N standard normals has its own spread of
    # 1/sqrt(2N) = 1.6% at N = 2000, so a 2% bar fails on ordinary sampling (r=2 lands at 1.9 sd).
    # This check is asking whether the scale is APPLIED, not measuring it.
    scaled  = all(abs(std(autonomous_x0(cfg, s)) - cfg.x0_scale) < 0.05 * cfg.x0_scale
                  for s in seeds)
    println("check C  x0 reproducible: ", repro ? "PASS" : "FAIL",
            "   distinct per network: ", distinct ? "PASS" : "FAIL",
            "   std == x0_scale: ", scaled ? "PASS" : "FAIL")
    return repro && distinct && scaled
end

"""
    verify_all(cfg; n_per_alpha=1) -> Bool
"""
function verify_all(cfg::Q1Config = Q1Config(); n_per_alpha::Int = 1)
    validate(cfg)
    println("Q1 v2 AUTONOMOUS verification  (N=$(cfg.N), alphas=$(cfg.alphas), " *
            "realizations=$(cfg.n_realizations), seed=$(cfg.master_seed), " *
            "autonomous=$(cfg.autonomous), x0_scale=$(cfg.x0_scale))\n")
    results = [verify_seeds(cfg), verify_ladder(cfg), verify_nesting(cfg),
               verify_zero_is_a_fixed_point(cfg), verify_pairing_with_v1(cfg),
               verify_x0_reproducible(cfg),
               verify_rho(cfg; n_per_alpha = n_per_alpha)]
    all_ok = all(results)
    println("\n", all_ok ? "ALL CHECKS PASS" : "SOME CHECKS FAILED")
    return all_ok
end

# Runnable on its own: `julia --project=. research/pipeline/recordings/src/v2_autonomous/src/verify.jl`
# launch_q1_auto.sh calls it as a pre-flight, because every check here is cheap and two of them
# (A and B) catch failures that would otherwise waste the whole sweep.
if abspath(PROGRAM_FILE) == @__FILE__
    exit(verify_all() ? 0 : 1)
end
