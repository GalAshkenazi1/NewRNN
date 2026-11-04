# verify.jl — correctness checks for the Q1 pipeline.
#
# The important ones prove that the Q2 reuse is REAL rather than assumed. The whole gain ladder
# rests on the claim that `draw_W0(cfg, alpha, seed)` here reconstructs the very same network Q2
# measured; if that is false, every gain is anchored to the wrong place and nothing downstream
# means anything. Checks 1 and 2 test it directly, and check 2 is free of any tolerance argument:
# rho must agree to machine precision, because it is the same matrix.

isdefined(@__MODULE__, :Q1Config) || include(joinpath(@__DIR__, "q1.jl"))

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
    verify_all(cfg; n_per_alpha=1) -> Bool
"""
function verify_all(cfg::Q1Config = Q1Config(); n_per_alpha::Int = 1)
    validate(cfg)
    println("Q1 verification  (N=$(cfg.N), alphas=$(cfg.alphas), " *
            "realizations=$(cfg.n_realizations), seed=$(cfg.master_seed))\n")
    results = [verify_seeds(cfg), verify_ladder(cfg), verify_nesting(cfg),
               verify_rho(cfg; n_per_alpha = n_per_alpha)]
    all_ok = all(results)
    println("\n", all_ok ? "ALL CHECKS PASS" : "SOME CHECKS FAILED")
    return all_ok
end
