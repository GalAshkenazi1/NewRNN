#!/usr/bin/env julia
# verify.jl — Step 1: equivalence of the v2 optimizations against the v1 oracle.
#
# Question: does cutting k (2000 -> 600) and amortizing the QR (reorth_every 1 -> 5) change the
# ANSWER, or only the cost?
#
# Method. The comparison is made WITHIN ONE PROCESS on the SAME W0 and the SAME initial state, so
# the only difference between the two runs is (k, reorth_every). Rebuilding from v1's recorded
# seed alone is not enough: `lyap_at` draws a fresh random initial state, and two different
# trajectories would confound a genuine k-effect with ordinary trajectory noise. We therefore
# re-seed the global RNG immediately before each call.
#
# v1's recorded value is also shown, but only as a loose cross-check — it came from a different
# initial state, so it can only agree to within convergence noise, not exactly.
#
#   julia --project=. research-new/q2_critical_gain/v2/src/verify.jl --quick   # validate the script
#   julia --project=. -t 8 research-new/q2_critical_gain/v2/src/verify.jl      # real check at N=2000

include(joinpath(@__DIR__, "q2.jl"))
using Printf

const V1_COUNTS = joinpath(@__DIR__, "..", "..", "v1", "results",
                           "q2_20261021T153017", "counts.csv")

"""
    pick_cells(df; alphas) -> DataFrame

One stress cell per alpha: the gain with the LARGEST positive-exponent count, i.e. the case most
at risk from a truncated k.
"""
function pick_cells(df::DataFrame; alphas = [1.0, 1.5, 1.9, 2.0])
    out = NamedTuple[]
    for a in alphas
        s = df[df.alpha .== a, :]
        isempty(s) && continue
        r = s[argmax(s.n_lyap_positive), :]
        push!(out, (; alpha = r.alpha, realization = r.realization, seed = r.seed, g = r.g,
                    v1_npos = r.n_lyap_positive, v1_mle = r.mle))
    end
    return DataFrame(out)
end

"""
    compare_cell(cell; N, acc_T, k_ref, k_opt, q_ref, q_opt, state_seed)

Recompute one cell under the reference and optimized settings on an identical network and
identical initial state.
"""
function compare_cell(cell; N::Int, acc_T::Int, k_ref::Int, k_opt::Int,
                      q_ref::Int = 1, q_opt::Int = 5, state_seed::Int = 20261101)
    cfg_ref = Q2ConfigV2(mode = :spectrum, N = N, warmup_T = 500, align_T = 200,
                         acc_T = acc_T, reorth_every = q_ref)
    cfg_opt = Q2ConfigV2(mode = :spectrum, N = N, warmup_T = 500, align_T = 200,
                         acc_T = acc_T, reorth_every = q_opt)

    rnn = draw_W0(cfg_ref, cell.alpha, cell.seed)

    Random.seed!(state_seed)                      # identical initial state for both
    t_ref = @elapsed spec_ref = lyap_at(cfg_ref, rnn, cell.g; k = k_ref, acc_T = acc_T)
    Random.seed!(state_seed)
    t_opt = @elapsed spec_opt = lyap_at(cfg_opt, rnn, cell.g; k = k_opt, acc_T = acc_T)

    npos_ref, npos_opt = count(>(0), spec_ref), count(>(0), spec_opt)
    return (; cell.alpha, cell.realization, cell.g,
            npos_ref, npos_opt, dnpos = npos_opt - npos_ref,
            mle_ref = spec_ref[1], mle_opt = spec_opt[1],
            dmle = spec_opt[1] - spec_ref[1],
            truncated = npos_opt > 0.8 * k_opt,
            v1_npos = cell.v1_npos, v1_mle = cell.v1_mle,
            t_ref, t_opt, speedup = t_ref / t_opt)
end

function main(argv = ARGS)
    quick = "--quick" in argv
    N, acc_T, k_ref, k_opt = quick ? (300, 400, 300, 100) : (2000, 2000, 2000, 600)
    alphas = quick ? [1.5, 2.0] : [1.0, 1.5, 1.9, 2.0]

    df = CSV.read(V1_COUNTS, DataFrame)
    cells = pick_cells(df; alphas = alphas)
    println("Equivalence check  (", quick ? "QUICK" : "FULL", ")")
    println("  N=$N  acc_T=$acc_T   reference k=$k_ref,q=1   optimized k=$k_opt,q=5")
    println("  cells: $(nrow(cells))   threads: $(Threads.nthreads())\n")

    res = Vector{Any}(undef, nrow(cells))
    Threads.@threads for i in 1:nrow(cells)
        res[i] = compare_cell(cells[i, :]; N = N, acc_T = acc_T,
                              k_ref = k_ref, k_opt = k_opt)
    end
    out = DataFrame(res)

    @printf("%-6s %-8s %7s %7s %6s %11s %11s %10s %7s\n",
            "alpha", "g", "ref", "opt", "diff", "mle_ref", "mle_opt", "dmle", "speedup")
    for r in eachrow(out)
        @printf("%-6.2f %-8.4f %7d %7d %6d %11.6f %11.6f %10.2e %6.1fx\n",
                r.alpha, r.g, r.npos_ref, r.npos_opt, r.dnpos, r.mle_ref, r.mle_opt,
                r.dmle, r.speedup)
    end

    # --- pass criteria ---
    untrunc = out[.!out.truncated, :]
    counts_ok = all(untrunc.dnpos .== 0)
    mle_ok = all(abs.(out.dmle) .< 1e-3)
    println()
    println(counts_ok ? "PASS counts: identical on every untruncated cell" :
                        "FAIL counts: $(count(!=(0), untrunc.dnpos)) cell(s) differ")
    println(mle_ok ? "PASS mle: all |dmle| < 1e-3" :
                     "FAIL mle: max |dmle| = $(maximum(abs.(out.dmle)))")
    println("     any truncated (n_pos > 0.8k): $(any(out.truncated))")
    @printf("     median speedup: %.1fx\n", median(out.speedup))

    # loose cross-check against v1's recorded values (different initial state)
    println("\nv1 cross-check (loose — v1 used a different initial state):")
    for r in eachrow(out)
        @printf("  alpha=%.2f  n_pos v1=%d vs ref=%d (d=%+d)   mle v1=%+.6f vs ref=%+.6f\n",
                r.alpha, r.v1_npos, r.npos_ref, r.npos_ref - r.v1_npos, r.v1_mle, r.mle_ref)
    end

    CSV.write(joinpath(@__DIR__, "..", "results", "equivalence.csv"), out)
    return (counts_ok && mle_ok) ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
