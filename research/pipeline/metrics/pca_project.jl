#!/usr/bin/env julia
# Project every recording onto its own first three principal components.
#
#   julia --project=. -t 16 research/pipeline/metrics/pca_project.jl --out results/pcs/levy_n3000
#   julia --project=. -t 16 research/pipeline/metrics/pca_project.jl --out <dir> \
#       --families lognormal,gauss_plus_spatial,lognormal_plus_spatial
#
# --families selects by the index's `family` column, the way --alphas selects by `alpha`.
# The weight-families corpus has no alpha at all -- the column is `missing` there -- so
# the two selectors are not interchangeable, and `family` is carried into pcs_index.csv
# so a reader never has to re-join to know which corpus a row came from.
#
# Writes one small .npz per recording plus an index of the explained variance, so the
# trajectories can be LOOKED at without re-reading 389 GB. Each output is 3 x T Float32
# (180 kB) against a 360 MB input.
#
# STRIDE DEFAULTS TO 1, and that is not laziness. Striding a trajectory ALIASES periodic
# orbits: the first run used stride 10 and 16 of 1080 recordings -- all autonomous, all
# alpha <= 1.5, all inside the gain window -- are limit cycles whose period divides 10, so
# every tenth sample landed on the same phase and the subsample came out constant. Their
# total_var read 1e-27 against a true 19.6, which made a live oscillation look dead. Any
# fixed stride has this failure mode and no safe value exists, because the periods are a
# property of the data. 180 kB per recording is the whole cost of not having it.
#
# The PCs are each recording's OWN, not a shared basis. Two recordings at different gains
# live in differently shaped clouds and there is no common frame that flatters both; what
# the scatter is for is the SHAPE of one attractor -- a fixed point, a loop, a sheet, a
# chaotic blob -- and that shape is a property of the cloud, not of the axes it is drawn on.
# `explained` says how much of the variance the picture actually contains, and it is the
# first thing to read: three PCs out of a D = 500 attractor show you a shadow.
#
# Randomized SVD, not a full eigendecomposition: the top 3 of a 3000 x 3000 covariance costs
# ~30 s with `eigen`, while sketching X onto 9 random directions with 2 power iterations
# costs ~0.1 s and agrees to the digits a scatter plot can show. The sketch is seeded from
# the rec_id, so the same recording always gives the same picture.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."); io = devnull)
using HeavyRNN, CSV, DataFrames, NPZ, Random, LinearAlgebra, Statistics, JSON, Printf, Dates
using Base.Threads: @threads, nthreads, Atomic, atomic_add!

const REPO = normpath(joinpath(@__DIR__, "..", ".."))

function parse_args(argv)
    opts = Dict{String,Any}("out" => joinpath(REPO, "results/pcs/levy_n3000"),
                            "data-root" => joinpath(REPO, "data"),
                            "stride" => 1, "n-pc" => 3, "drive" => "", "alphas" => "",
                            "families" => "")
    i = 1
    while i <= length(argv)
        k = lstrip(argv[i], '-')
        haskey(opts, k) || error("unknown option $(argv[i]); known: $(sort(collect(keys(opts))))")
        v = argv[i + 1]
        opts[k] = opts[k] isa Int ? parse(Int, v) : v
        i += 2
    end
    return opts
end

"""
    randomized_pcs(X, k, rng; n_power=2) -> (scores, explained, total_var)

Top-`k` principal components of an N x T matrix whose COLUMNS are the points.

`scores` is k x T, the projection of each time point onto the top-k directions.
`explained` is the fraction of total variance each component carries. Returned separately
from the scores because a picture of three components is honest only next to that number.
"""
function randomized_pcs(X::Matrix{Float64}, k::Int, rng::AbstractRNG; n_power::Int = 2)
    N, T = size(X)
    mu = vec(mean(X, dims = 2))
    Xc = X .- mu
    total_var = sum(abs2, Xc) / (T - 1)

    sketch = Xc * randn(rng, T, min(k + 6, T))          # N x (k+6)
    for _ in 1:n_power                                   # power iterations sharpen the gap
        sketch = Xc * (Xc' * sketch)
    end
    Q = Matrix(qr(sketch).Q)
    B = Q' * Xc                                          # (k+6) x T, small
    F = svd(B)
    comps  = Q * F.U[:, 1:k]                             # N x k, orthonormal directions
    scores = comps' * Xc                                 # k x T
    explained = (F.S[1:k] .^ 2 ./ (T - 1)) ./ max(total_var, eps())
    return scores, explained, total_var
end

function main()
    opts   = parse_args(ARGS)
    outdir = abspath(opts["out"])
    stride = opts["stride"]
    k      = opts["n-pc"]
    mkpath(joinpath(outdir, "scores"))

    idx = CSV.read(joinpath(opts["data-root"], "index.csv"), DataFrame)
    isempty(opts["drive"])  || (idx = idx[idx.drive .== opts["drive"], :])
    isempty(opts["alphas"]) || (as = parse.(Float64, split(opts["alphas"], ","));
                                idx = idx[coalesce.(in.(idx.alpha, Ref(as)), false), :])
    isempty(opts["families"]) || (fs = split(opts["families"], ",");
                                  idx = idx[in.(idx.family, Ref(fs)), :])
    n = nrow(idx)
    println("recordings : $n\nout        : $outdir\nstride     : $stride   n_pc: $k\n" *
            "threads    : $(nthreads())")

    rows = Vector{Any}(undef, n)
    done = Atomic{Int}(0)
    t0   = time()
    @threads for i in 1:n
        r  = idx[i, :]
        X  = Float64.(npzread(joinpath(opts["data-root"], r.path))["X"])
        Xs = X[:, 1:stride:end]
        rng = MersenneTwister(hash((r.rec_id, :pca)) % typemax(Int32))
        scores, explained, total_var = randomized_pcs(Xs, k, rng)
        npzwrite(joinpath(outdir, "scores", string(r.rec_id, ".npz")),
                 Dict("scores" => Float32.(scores), "explained" => explained))
        rows[i] = (rec_id = r.rec_id, drive = r.drive, alpha = r.alpha,
                   family = r.family, family_param = r.family_param,
                   gain_index = r.gain_index, g = r.g, label = r.label,
                   realization = r.realization, M = size(X, 1), T_sub = size(Xs, 2),
                   stride = stride, total_var = total_var,
                   (Symbol("pc$(j)_var") => explained[j] for j in 1:k)...,
                   pc_var_sum = sum(explained))
        d = atomic_add!(done, 1) + 1
        d % 100 == 0 && @info "progress" done = "$d/$n" elapsed_min = round((time()-t0)/60, digits=1)
    end

    CSV.write(joinpath(outdir, "pcs_index.csv"), DataFrame(collect(rows)))
    open(joinpath(outdir, "manifest.json"), "w") do io
        JSON.print(io, Dict("created" => string(now()), "n_recordings" => n,
                            "stride" => stride, "n_pc" => k,
                            "data_root" => opts["data-root"],
                            "drive" => opts["drive"], "alphas" => opts["alphas"],
                            "families" => opts["families"],
                            "note" => "per-recording PCs; scores are k x T_sub Float32"), 2)
    end
    @printf("wrote %s  (%.1f min)\n", joinpath(outdir, "pcs_index.csv"), (time()-t0)/60)
end

main()
