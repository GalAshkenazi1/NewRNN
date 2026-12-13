#!/usr/bin/env julia
# STEP 1 GATE. Spectra of the new families at side = 25 (N = 625), before any sweep.
#
#   julia --project=. -t 10 research/studies/spatial_n625/src/gate_spectra.jl
#
# A family whose leading eigenvalue is REAL AND ISOLATED has no chaos onset: above g*_eig
# it saturates into a frozen pattern and the MLE never crosses zero, so there is no g*_MLE
# to find. Landmarks on such a family spend hours proving that. This script answers it in
# minutes, and picks the parameter grids the landmark stage will use.
using Pkg; Pkg.activate(joinpath(@__DIR__, "..", "..", ".."); io = devnull)
using HeavyRNN, LinearAlgebra, Statistics, Random, Printf

const SIDE = 25
const N = SIDE^2
const SEEDS = [20261102, 20261103, 20261104]

"rho, how real and how isolated the leading eigenvalue is, and how hollow the bulk is."
function spec(W)
    ev = eigvals(Matrix(W)); a = abs.(ev)
    p = sortperm(a; rev = true); top = ev[p[1]]; rho = a[p[1]]
    (rho = rho, im_frac = abs(imag(top)) / rho, gap = a[p[2]] / rho,
     frac_half = count(<(rho / 2), a) / length(a))
end

banner(t) = (println(); println(t); println("-"^length(t)))

banner("reference: unstructured Gaussian at N = $N")
for sd in SEEDS[1:1]
    s = spec(build_family_rnn("gauss", N, 0.0, sd; side = SIDE).W)
    @printf("  rho=%.4f  |Im|/rho=%.3f  2nd/rho=%.3f  frac<rho/2=%.3f\n",
            s.rho, s.im_frac, s.gap, s.frac_half)
end

banner("1. sparse_dale  (degree = 50, 80/20 E/I, balanced) -- lambda sweep")
@printf("%8s %10s %9s %9s %9s %10s %12s %10s\n",
        "lambda","rho","|Im|/rho","2nd/rho","<rho/2","degree","mean*sqrtN","Dale ok")
for lam in (0.5, 1.0, 2.0, 4.0, 8.0)
    rs = [spec(build_family_rnn("sparse_dale", N, lam, sd; side = SIDE).W) for sd in SEEDS]
    W = build_family_rnn("sparse_dale", N, 1.0 * lam, SEEDS[1]; side = SIDE).W
    deg = mean(count(!iszero, view(W, i, :)) for i in 1:N)
    dale = all(j -> begin
        col = filter(!iszero, view(W, :, j))
        isempty(col) || all(>(0), col) || all(<(0), col)
    end, 1:N)
    @printf("%8.2f %10.4f %9.3f %9.3f %9.3f %10.1f %12.2e %10s\n",
            lam, mean(x->x.rho, rs), mean(x->x.im_frac, rs), mean(x->x.gap, rs),
            mean(x->x.frac_half, rs), deg, mean(W) * sqrt(N), dale)
end

banner("2. dog_spatial  (lambda1=1, lambda2=3) -- c sweep")
rho_K = maximum(abs, eigvals(Symmetric(dog_kernel(SIDE, 1.0, 3.0))))
rho_R = maximum(abs, eigvals(build_family_rnn("gauss", N, 0.0, SEEDS[1]; side = SIDE).W)) * sqrt(N)
c_star = 1 / (1 + (rho_K / rho_R)^2)
@printf("  rho(K_DoG) = %.2f   rho(R) = %.2f   predicted crossing c* = %.4f\n",
        rho_K, rho_R, c_star)
@printf("  (same formula on the exponential kernel at side 55 gives %.4f, and the measured band there was c <~ 0.05)\n",
        1 / (1 + (303.944 / 55.875)^2))
@printf("%8s %10s %9s %9s %9s\n", "c", "rho", "|Im|/rho", "2nd/rho", "<rho/2")
for c in (0.01, 0.032, 0.05, 0.1, 0.2, 0.4)
    rs = [spec(build_family_rnn("dog_spatial", N, c, sd; side = SIDE).W) for sd in SEEDS]
    @printf("%8.3f %10.4f %9.3f %9.3f %9.3f\n", c, mean(x->x.rho, rs),
            mean(x->x.im_frac, rs), mean(x->x.gap, rs), mean(x->x.frac_half, rs))
end

banner("3. mult_spatial -- lambda sweep, against the circular-law prediction")
# The generalised circular law for independent entries of variance S_ij/N predicts
# rho = sqrt(rho(S)). Here S = M.^2 is circulant and nonnegative, so its largest eigenvalue
# IS its row sum = N*mean(M^2) = N exactly, for every lambda -- the prediction is rho = 1
# regardless of how the variance is distributed. Any measured departure is the law failing,
# not the family being wide: at small lambda only a handful of entries per row carry real
# variance, so the matrix is effectively sparse and leaves the universality class.
@printf("%8s %10s %9s %9s %9s %14s\n","lambda","rho","|Im|/rho","2nd/rho","<rho/2","circ. law")
for lam in (0.5, 1.0, 2.0, 4.0, 8.0)
    rs = [spec(build_family_rnn("mult_spatial", N, lam, sd; side = SIDE).W) for sd in SEEDS]
    D = torus_distances(SIDE); M = exp.(.-D ./ lam); M ./= sqrt(mean(abs2, M))
    S = M .^ 2 ./ N                       # per-entry variance of the unit-gain W
    @printf("%8.2f %10.4f %9.3f %9.3f %9.3f %14.4f\n", lam, mean(x->x.rho, rs),
            mean(x->x.im_frac, rs), mean(x->x.gap, rs), mean(x->x.frac_half, rs),
            sqrt(maximum(abs, eigvals(Symmetric(S)))))
end
println("\nGATE: a family is usable if the leading eigenvalue is NOT both real (|Im|/rho ~ 0)")
println("and isolated (2nd/rho well below 1). Gaussian reference above is the usable case.")
