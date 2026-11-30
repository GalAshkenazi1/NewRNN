#!/usr/bin/env julia
# g*_theory(N, alpha) from Xie, Mihalas & Kusmierz (NeurIPS 2025), Eq. (7):
#
#     g* = exp(-<Xi_{N,alpha}>),    Xi_{N,alpha} = (1/alpha) * ln( (1/N) * sum_j |z_j|^alpha )
#
# with z_j ~ L_alpha(1), i.i.d., N of them. This is the ANNEALED prediction: it is the critical
# width of the weight distribution for the Kesten process obtained by linearizing the annealed
# dynamics around x = 0, where the weights are redrawn every step. Appendix J of the paper notes
# it underestimates the mean quenched transition, which is what our runs measure.
#
# Note the expectation sits OUTSIDE the log and cannot be moved inside: for a stable law of index
# alpha, E|z|^p is infinite at p = alpha exactly, so <(1/N) sum |z_j|^alpha> diverges while
# <ln((1/N) sum |z_j|^alpha)> is finite. The Monte Carlo therefore averages the LOG, per draw.
#
# This is HeavyRNN.predict_critical_gain's formula. It is re-implemented here only to thread it and
# to reuse per-thread buffers -- the serial version needs ~25 min for this grid, this needs ~1.
# verify() below checks the two against each other at a small N before the grid is run.
#
#   julia --project=. -t auto research-new/figures/gain_transition/gstar_theory.jl

using HeavyRNN, Random, Printf, Base.Threads

const N = 2000
const ALPHAS = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.375, 1.5, 1.625, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]
const NSAMP = 120_000          # Monte Carlo draws of Xi per repeat
const NREP = 4                 # independent repeats, to report the MC error honestly

"""One draw of Xi_{N,alpha}, writing z into `buf`. `rng` is the caller's, so threads never share."""
function xi_draw!(buf::Vector{Float64}, alpha::Float64, rng::AbstractRNG)
    n = length(buf)
    inv_a = 1.0 / alpha
    s = 0.0
    @inbounds @simd for j in 1:n
        # Chambers-Mallows-Stuck for a SYMMETRIC alpha-stable with scale 1, i.e. characteristic
        # function exp(-|k|^alpha) -- the paper's L_alpha(1), and the same formula the package's
        # make_symmetric_stable_sampler uses.
        th = (rand(rng) - 0.5) * pi
        E = randexp(rng)
        z = sin(alpha * th) / cos(th)^inv_a * (cos(th * (1 - alpha)) / E)^((1 - alpha) * inv_a)
        s += abs(z)^alpha
    end
    return inv_a * log(s / n)
end

"""Mean of Xi over `nsamp` draws, split across threads."""
function mean_xi(n::Int, alpha::Float64, nsamp::Int, seed::Int)
    nt = nthreads()
    parts = zeros(Float64, nt)
    counts = zeros(Int, nt)
    @threads for t in 1:nt
        rng = Xoshiro(seed + 7919 * t)          # distinct stream per thread
        buf = Vector{Float64}(undef, n)
        acc, c = 0.0, 0
        for k in t:nt:nsamp                      # static stripe; work per draw is uniform
            acc += xi_draw!(buf, alpha, rng)
            c += 1
        end
        parts[t], counts[t] = acc, c
    end
    return sum(parts) / sum(counts)
end

g_theory(n, alpha, nsamp, seed) = exp(-mean_xi(n, alpha, nsamp, seed))

"""Agreement with the package's own serial implementation, and with the one closed form available."""
function verify()
    for (a, nn) in ((1.0, 200), (1.5, 200), (2.0, 200))
        Random.seed!(11)
        ref = predict_critical_gain(nn, a; n_samples = 60_000)
        mine = g_theory(nn, a, 60_000, 11)
        rel = abs(mine - ref) / ref
        @printf("  check vs predict_critical_gain: alpha=%-4g N=%d  %.5f vs %.5f  (rel %.2e)\n",
                a, nn, mine, ref, rel)
        rel < 5e-3 || error("threaded MC disagrees with predict_critical_gain at alpha=$a")
    end
    # At alpha = 2, <z^2> = 2 exactly, so Xi -> ln(sqrt(2)) and g* -> 1/sqrt(2) as N -> infinity.
    big = g_theory(2_000_000, 2.0, 200, 5)
    @printf("  check vs closed form: alpha=2, N=2e6  %.6f vs 1/sqrt(2)=%.6f\n", big, 1 / sqrt(2))
    abs(big - 1 / sqrt(2)) < 2e-3 || error("alpha=2 large-N limit is not 1/sqrt(2)")
end

println("threads: ", nthreads())
println("verifying ...")
verify()

out = joinpath(@__DIR__, "out", "gstar_theory_N2000.csv")
mkpath(dirname(out))
println("\ngrid (N = $N) ...")
open(out, "w") do io
    println(io, "alpha,N,g_theory,mc_sem,n_samples,n_repeats")
    for a in ALPHAS
        # Independent repeats with distinct seeds: their spread IS the Monte Carlo error, which
        # beats a within-run standard error that would assume the estimator is linear in the draws.
        vals = [g_theory(N, a, NSAMP, 20261130 + 1000r + round(Int, 100a)) for r in 1:NREP]
        m = sum(vals) / NREP
        sem = sqrt(sum((vals .- m) .^ 2) / (NREP - 1)) / sqrt(NREP)
        @printf("  alpha=%-6g  g*_theory=%.6f  +/- %.1e\n", a, m, sem)
        println(io, "$a,$N,$m,$sem,$(NSAMP * NREP),$NREP")
    end
end
println("wrote ", out)
