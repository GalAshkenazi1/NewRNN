#!/usr/bin/env julia
# Spectra of W = sqrt(1-c) R + sqrt(c) K as c runs 0 -> 1.
#
#   julia --project=. -t 10 research/studies/weight_families/src/c_sweep_spectra.jl
#
# ONE R, reused at every c. The panels then differ only by the mixing weight, so anything
# that changes across them is the kernel arriving and not a different random draw -- the
# same common-random-numbers argument the sdPR centers use.
using Pkg; Pkg.activate(joinpath(@__DIR__, "..", "..", ".."); io = devnull)
using HeavyRNN, LinearAlgebra, Statistics, Random, NPZ, Printf

const SIDE = 55
const N = SIDE^2
PANELS = [0.0, 0.01, 0.032, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]      # 0.01-0.05 are the corpus
CURVE  = vcat(0.0, 10 .^ range(-3, 0, length = 28))               # for rho(c), Im(c)

K = spatial_kernel(SIDE, 1.0)
Random.seed!(20261102)
R = randn(N, N); R ./= sqrt(mean(abs2, R))        # unit rms, drawn ONCE

spec(c) = eigvals(sqrt(1 - c) .* R .+ sqrt(c) .* K)

d = Dict{String,Any}()
@printf("%-8s %10s %12s %12s %10s\n", "c", "rho", "leading Re", "leading Im", "|Im|/rho")
for c in PANELS
    ev = spec(c); a = abs.(ev); rho = maximum(a); top = ev[argmax(a)]
    d["c_" * replace(@sprintf("%.3f", c), "." => "p")] = Float32.(hcat(real(ev), imag(ev)))
    @printf("%-8.3f %10.3f %12.4f %12.4f %10.4f\n", c, rho, real(top), imag(top),
            abs(imag(top)) / rho)
end
d["panels"] = collect(PANELS)

rhos = Float64[]; ims = Float64[]; frac2 = Float64[]
for c in CURVE
    ev = spec(c); a = abs.(ev); rho = maximum(a); top = ev[argmax(a)]
    push!(rhos, rho); push!(ims, abs(imag(top)) / rho)
    push!(frac2, count(<(rho / 2), a) / N)
end
d["curve_c"] = collect(CURVE); d["curve_rho"] = rhos
d["curve_im"] = ims; d["curve_frac2"] = frac2

out = joinpath(@__DIR__, "..", "results", "weight_dist", "c_sweep_spectra.npz")
npzwrite(out, d); println("\nwrote ", out)
