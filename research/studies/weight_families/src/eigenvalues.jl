#!/usr/bin/env julia
# The spectrum of W0 for every weight family in the corpus.
#
#   julia --project=. -t 10 research/studies/weight_families/src/eigenvalues.jl
#
# Rebuilds each network from the seed `results/<corpus>/data/index.csv` stores and takes the full eigenvalue
# decomposition of W0 -- the unit-gain matrix, before `set_gain!` touches it. Writes one npz
# per (family, param, realization) plus an index of the derived numbers.
#
# WHY THIS IS A REBUILD AND NOT A READ. W0 is never recorded: it is 73 MB at N = 3025 and
# 648 of them would be 47 GB, against trajectories that are the actual measurement. The seed
# is recorded instead, and `build_family_rnn` is the single definition both the landmark
# sweep and the recording sweep draw from (src/weight_families.jl), so seeding it again
# reproduces the matrix exactly. `rho_W0` is in the index for every recording, so the rebuild
# is CHECKED rather than trusted: a mismatch beyond float noise means the two paths have
# diverged and the figure would be of a network nobody measured.
#
# EIGENVALUES, NOT SINGULAR VALUES. The landmark g*_eig = 1/rho(W0) is about the spectral
# radius of a NON-symmetric matrix, so the quantity is the eigenvalue of largest modulus and
# it is generally complex. `eigvals` on a general real matrix returns a complex vector; the
# cost is the Hessenberg reduction, ~10/3 N^3, a few seconds at N = 3000.
#
# The spatial families' kernel is symmetric, so in their sum the structured part contributes
# a REAL spectrum and the random part a disc. That the two are visibly different objects in
# the same plane is the point of drawing this at all.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."); io = devnull)
using HeavyRNN, CSV, DataFrames, NPZ, LinearAlgebra, Statistics, JSON, Printf, Dates
using Base.Threads: @threads, nthreads

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const OUT  = joinpath(REPO, "studies", "weight_families", "results", "eigenvalues")

"""One row per distinct network in the corpus: (family, param, alpha, realization, seed, N)."""
function networks()
    idx = CSV.read(joinpath(REPO, "data", "index.csv"), DataFrame)
    # One recording per network is enough -- every rung and both drives share W0 and so
    # share the seed. `unique` on the identity keys picks the first of each.
    u = unique(idx, [:family, :family_param, :alpha, :realization])
    return sort!(u, [:family, :family_param, :alpha, :realization])
end

"The shape parameter `build_family_rnn` wants: alpha for levy, family_param otherwise."
param_of(r) = r.family == "levy" ? Float64(r.alpha) : Float64(r.family_param)

function main()
    # One BLAS thread per task: `eigvals` is called from inside `@threads`, and letting
    # each call spawn its own BLAS pool oversubscribes the box several times over. The
    # parallelism that pays here is across matrices, not within one.
    BLAS.set_num_threads(1)
    mkpath(joinpath(OUT, "spectra"))
    nets = networks()
    n = nrow(nets)
    println("networks : $n\nthreads  : $(nthreads())\nout      : $OUT")

    rows = Vector{Any}(undef, n)
    t0 = time()
    @threads for i in 1:n
        r = nets[i, :]
        p = param_of(r)
        rnn = build_family_rnn(r.family, r.N, p, r.seed)
        W = Matrix{Float64}(rnn.W)
        ev = eigvals(W)

        rho = maximum(abs, ev)
        # The stored rho is the one every landmark in the corpus was computed from. If the
        # rebuild does not reproduce it, nothing downstream of this script is about the
        # networks that were actually recorded.
        drho = abs(rho - r.rho_W0) / r.rho_W0
        drho < 1e-8 || error("rebuild mismatch for $(r.family) p=$p r$(r.realization): " *
                             "rho $rho vs stored $(r.rho_W0) (rel $drho)")

        tag = string(r.family, "_", replace(@sprintf("%.2f", p), "." => "p"),
                     "_r", lpad(r.realization, 2, '0'))
        npzwrite(joinpath(OUT, "spectra", tag * ".npz"),
                 Dict("re" => real(ev), "im" => imag(ev)))

        # Two numbers worth having without reopening the file. `spectral_gap` is the
        # distance from the leading modulus to the next one: a spectrum with one detached
        # outlier (what a structured mode looks like) has a large gap, a bulk disc has none.
        mods = sort(abs.(ev); rev = true)
        rows[i] = (family = r.family, param = p, alpha = r.alpha,
                   realization = r.realization, seed = r.seed, N = r.N, tag = tag,
                   rho = rho, rho_stored = r.rho_W0, rho_rel_err = drho,
                   mod2 = mods[2], spectral_gap = (mods[1] - mods[2]) / mods[1],
                   max_im = maximum(abs, imag(ev)),
                   frac_real = mean(abs.(imag(ev)) .< 1e-10),
                   g_star_eig = r.g_star_eig, g_star_mle = r.g_star_mle)
    end

    df = DataFrame(collect(rows))
    CSV.write(joinpath(OUT, "spectra_index.csv"), df)
    open(joinpath(OUT, "manifest.json"), "w") do io
        JSON.print(io, Dict("created" => string(now()), "n_networks" => n,
                            "note" => "eigvals(W0) per network; W0 rebuilt from the " *
                                      "index seed and checked against the stored rho_W0"), 2)
    end
    @printf("wrote %s  (%.1f min)\n", joinpath(OUT, "spectra_index.csv"), (time() - t0) / 60)
end

main()
