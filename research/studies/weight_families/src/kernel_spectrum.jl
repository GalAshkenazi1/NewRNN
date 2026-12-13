#!/usr/bin/env julia
# Eigenvalues of the spatial kernel K, and of the sums it goes into.
#
#   julia --project=. -t 10 research/studies/weight_families/src/kernel_spectrum.jl
#
# K is symmetric (r_ij = r_ji), so its spectrum is REAL -- that is the whole reason it is
# never a family on its own. It is also block-circulant under periodic boundaries, so its
# eigenvalues are exactly the 2D DFT of its first row. Both are computed here: the dense
# `eigvals` and the transform, so the figure can show they agree rather than assert it.
using Pkg; Pkg.activate(joinpath(@__DIR__, "..", "..", ".."); io = devnull)
using HeavyRNN, LinearAlgebra, Statistics, Random, NPZ, Printf

"2D DFT of a side x side array, written out rather than pulling in FFTW for one 55x55 call."
function dft2(A::AbstractMatrix)
    n, m = size(A)
    out = Matrix{Float64}(undef, n, m)
    @inbounds for kx in 0:n-1, ky in 0:m-1
        acc = 0.0 + 0.0im
        for x in 0:n-1, y in 0:m-1
            acc += A[x+1, y+1] * cis(-2pi * (kx * x / n + ky * y / m))
        end
        out[kx+1, ky+1] = real(acc)
    end
    return out
end

const SIDE = 55
const N = SIDE^2
out = joinpath(@__DIR__, "..", "results", "weight_dist", "kernel_spectrum.npz")
d = Dict{String,Any}()

for lam in (1.0, 3.0)
    K = spatial_kernel(SIDE, lam)                       # unit rms, zero diagonal
    ev = sort(eigvals(Symmetric(K)); rev = true)        # real by construction

    # block-circulant: eigenvalues are the 2D DFT of the first COLUMN, laid out on the grid
    col = reshape(K[:, 1], SIDE, SIDE)
    dft = dft2(col)                                     # see above; imaginary part is roundoff

    @printf("lambda=%.1f  rho=%.4f  max|Im eig|=%.2e  max|eig - dft|=%.2e  mean=%.4f\n",
            lam, maximum(abs, ev), maximum(abs, imag.(eigvals(K))),
            maximum(abs, sort(vec(dft); rev = true) .- ev), mean(K))
    d["ev_lam$(Int(lam))"]  = ev
    d["dft_lam$(Int(lam))"] = dft                        # SIDE x SIDE, indexed by (kx, ky)
    d["row_lam$(Int(lam))"] = K[1:SIDE, 1]               # one row of the sheet, for the profile
end

# the spectrum K actually appears in: W = sqrt(1-c) R + sqrt(c) K, at the corpus value
K = spatial_kernel(SIDE, 1.0)
for c in (0.0, 0.05)
    Random.seed!(20261102)
    R = randn(N, N); R ./= sqrt(mean(abs2, R))
    W = sqrt(1 - c) .* R .+ sqrt(c) .* K
    ev = eigvals(W) ./ maximum(abs, eigvals(W))
    d["sum_c$(replace(string(c), "." => "p"))"] = Float32.(hcat(real(ev), imag(ev)))
    @printf("c=%.2f  rho=%.4f  leading eigenvalue = %.4f %+.4fim\n",
            c, maximum(abs, eigvals(W)), real(ev[argmax(abs.(ev))]), imag(ev[argmax(abs.(ev))]))
end

# unnormalized radius, the number quoted in the docstring
Ku = spatial_kernel(SIDE, 1.0); Ku .*= 1.0
raw = sort(abs.(eigvals(Symmetric(spatial_kernel(SIDE, 1.0)))); rev = true)
@printf("\nnormalized K: top 3 |eig| = %.4f %.4f %.4f   (ratio 2nd/1st = %.4f)\n",
        raw[1], raw[2], raw[3], raw[2] / raw[1])
npzwrite(out, d)
println("wrote ", out)
