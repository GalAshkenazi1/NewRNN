"""
Dense crossing-fraction sweep for corrected g* analysis.

Computes #{Re(λ) > 1} / N_total for a fine alpha grid without storing full eigenvalue
arrays. Output is a compact CSV suitable for smooth corrected-g* interpolation.

Grid:
  alpha    : LinRange(0.5, 2.0, 31)
  g_ratio  : [0.9, 0.95, 1.0, 1.02, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]
  N        : 300
  n_trials : 20   → 6000 eigenvalues per condition

Output: research/weights_eigen/data_5x5/crossing_dense.csv

Usage (from repo root):
    julia --project=. research/weights_eigen/generate_crossing_dense.jl
"""

using HeavyRNN
using LinearAlgebra
using Dates
using Printf

const ALPHAS   = collect(LinRange(0.5, 2.0, 31))
const G_RATIOS = [0.9, 0.95, 1.0, 1.02, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]
const N        = 300
const N_TRIALS = 20
const OUT_FILE = joinpath(@__DIR__, "data_5x5", "crossing_dense.csv")

mkpath(dirname(OUT_FILE))

total   = length(ALPHAS) * length(G_RATIOS)
n_done  = 0
t_start = now()

println("Dense crossing-fraction sweep")
println("  N=$N  n_trials=$N_TRIALS  → $(N*N_TRIALS) eigenvalues/condition")
println("  Grid: $(length(ALPHAS)) α × $(length(G_RATIOS)) g/g* = $total conditions")
println("  Output: $OUT_FILE")
println("="^60)

# Write CSV header
rows = String[]
push!(rows, "alpha,g_ratio,N,n_trials,n_total,crossing_count,crossing_pct,g_star")

for alpha in ALPHAS
    g_star   = predict_critical_gain(N, alpha)
    sampler! = make_symmetric_stable_sampler(alpha)
    W        = zeros(Float64, N, N)

    for g_ratio in G_RATIOS
        g       = g_ratio * g_star
        count   = 0
        n_total = N * N_TRIALS

        for _ in 1:N_TRIALS
            sampler!(W, N, g)
            for ev in eigvals(W)
                if real(ev) > 1.0
                    count += 1
                end
            end
        end

        pct = 100.0 * count / n_total
        push!(rows, "$(round(alpha; digits=6)),$g_ratio,$N,$N_TRIALS,$n_total,$count,$(round(pct; digits=6)),$(round(g_star; digits=8))")

        global n_done += 1
        elapsed = Dates.value(now() - t_start) / 1000
        rate    = n_done / elapsed
        eta     = round(Int, (total - n_done) / max(rate, 1e-3))
        @printf("  [%d/%d] α=%.3f  g/g*=%.2f  crosses=%d/%d (%.3f%%)  ETA=%ds\n",
                n_done, total, alpha, g_ratio, count, n_total, pct, eta)
    end
end

# Write all at once
open(OUT_FILE, "w") do f
    println(f, join(rows, "\n"))
end

println("="^60)
println("Done. $n_done conditions → $OUT_FILE")
