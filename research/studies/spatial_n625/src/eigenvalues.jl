#!/usr/bin/env julia
# The spectrum of W0 for every network in the N = 625 spatial corpus.
#
#   julia --project=. -t 10 research/studies/spatial_n625/src/eigenvalues.jl
#
# W0 is the UNIT-GAIN matrix, before set_gain! touches it. It is never recorded -- the seed
# is -- and `build_family_rnn` is the single definition both the landmark sweep and the
# recording sweep draw from, so re-seeding reproduces it exactly. The index stores rho_W0
# for every recording, so this rebuild is CHECKED rather than trusted: a mismatch means the
# figure would be of a network nobody measured.
#
# Eigenvalues, not singular values: g*_eig = 1/rho(W0) is about the spectral radius of a
# NON-symmetric matrix, so the quantity is the eigenvalue of largest modulus and it is
# generally complex.
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."); io = devnull)
using HeavyRNN, CSV, DataFrames, NPZ, LinearAlgebra, Statistics, JSON, Printf, Dates

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const DATA = joinpath(REPO, "studies", "spatial_n625", "data")
const OUT  = joinpath(REPO, "studies", "spatial_n625", "results", "eigenvalues")
const SIDE = 25

"The fixed knobs each family was built with, as the launch scripts set them."
build_for(fam, param, seed) =
    fam == "sparse_dale"  ? build_family_rnn(fam, SIDE^2, param, seed; side = SIDE,
                                             degree = 50.0, exc_frac = 0.8) :
    fam == "dog_spatial"  ? build_family_rnn(fam, SIDE^2, param, seed; side = SIDE,
                                             lambda = 1.0, lambda2 = 3.0) :
                            build_family_rnn(fam, SIDE^2, param, seed; side = SIDE,
                                             lambda = 1.0)

function main()
    mkpath(OUT)
    idx = CSV.read(joinpath(DATA, "index.csv"), DataFrame)
    # one row per NETWORK: every rung and both drives share W0, hence share the seed
    u = sort!(unique(idx, [:family, :family_param, :realization]),
              [:family, :family_param, :realization])
    println("networks: ", nrow(u))

    rows = Vector{Any}(undef, nrow(u))
    for (i, r) in enumerate(eachrow(u))
        rnn = build_for(r.family, Float64(r.family_param), r.seed)
        ev = eigvals(Matrix(rnn.W))
        a = abs.(ev); p = sortperm(a; rev = true); rho = a[p[1]]; top = ev[p[1]]
        err = abs(rho - r.rho_W0)
        err < 1e-8 || error("rebuilt rho disagrees with the index for $(r.rec_id): " *
                            "$rho vs $(r.rho_W0) (diff $err). The recording sweep and this " *
                            "script are not building the same network.")
        key = @sprintf("%s_%s_r%02d", r.family, replace(string(r.family_param), "."=>"p"),
                       r.realization)
        npzwrite(joinpath(OUT, key * ".npz"),
                 Dict("ev" => Float32.(hcat(real(ev), imag(ev)))))
        rows[i] = (key = key, family = r.family, param = Float64(r.family_param),
                   realization = r.realization, seed = r.seed, rho = rho,
                   rho_index = r.rho_W0, rho_err = err,
                   top_re = real(top), top_im = imag(top), im_frac = abs(imag(top)) / rho,
                   gap = a[p[2]] / rho, frac_half = count(<(rho / 2), a) / length(a),
                   g_star_eig = r.g_star_eig, g_star_mle = r.g_star_mle,
                   ratio = r.g_star_mle / r.g_star_eig)
    end
    df = DataFrame(collect(rows))
    CSV.write(joinpath(OUT, "spectra_index.csv"), df)
    @printf("all %d rebuilds matched the index (max |drho| = %.1e)\n",
            nrow(df), maximum(df.rho_err))
    println("wrote ", joinpath(OUT, "spectra_index.csv"))
end

main()
