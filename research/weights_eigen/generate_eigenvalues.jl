"""
Generate weight matrix eigenvalues for the complex-plane visualization.

For each (alpha, N, g_ratio, trial), samples a random weight matrix using
HeavyRNN.jl's symmetric stable sampler, computes all N complex eigenvalues,
and saves (Re, Im) to a .npz file.

Grid:
  alpha    : [1.5, 1.75, 1.8, 1.9, 1.95, 2.0]
  N        : [200, 500, 1000]
  g_ratio  : [0.5, 0.9, 1.0, 1.1, 1.5]  (multiples of g*)
  n_trials : 3

Usage (from repo root):
    julia --project=. research/weights_eigen/generate_eigenvalues.jl
"""

using HeavyRNN
using LinearAlgebra
using NPZ
using Dates

const ALPHAS   = [1.5, 1.75, 1.8, 1.9, 1.95, 2.0]
const NS       = [200, 500, 1000]
const G_RATIOS = [0.5, 0.9, 1.0, 1.1, 1.5]
const N_TRIALS = 3
const DATA_DIR = joinpath(@__DIR__, "data")

mkpath(DATA_DIR)

total    = length(ALPHAS) * length(NS) * length(G_RATIOS) * N_TRIALS
n_done   = 0
t_start  = now()

println("Weights eigenvalue generation")
println("  Grid: $(length(ALPHAS)) α × $(length(NS)) N × $(length(G_RATIOS)) g/g* × $(N_TRIALS) trials = $total matrices")
println("  Output: $DATA_DIR")
println("="^60)

for N in NS
    for alpha in ALPHAS
        # predict_critical_gain is expensive (100k samples); compute once per (N, alpha)
        g_star = predict_critical_gain(N, alpha)
        sampler! = make_symmetric_stable_sampler(alpha)
        W = zeros(Float64, N, N)

        for g_ratio in G_RATIOS
            g = g_ratio * g_star

            for trial in 1:N_TRIALS
                alpha_str   = replace(string(round(alpha;   digits=2)), "." => "-")
                g_ratio_str = replace(string(round(g_ratio; digits=2)), "." => "-")
                fname = joinpath(DATA_DIR,
                    "eigen_a$(alpha_str)_N$(N)_gr$(g_ratio_str)_t$(trial).npz")

                if isfile(fname)
                    global n_done += 1
                    continue
                end

                sampler!(W, N, g)
                evals = eigvals(W)   # Vector{ComplexF64}

                npzwrite(fname, Dict(
                    "re"      => real.(evals),
                    "im"      => imag.(evals),
                    "alpha"   => Float64[alpha],
                    "N"       => Int64[N],
                    "g_ratio" => Float64[g_ratio],
                    "g"       => Float64[g],
                    "g_star"  => Float64[g_star],
                ))

                global n_done += 1
                elapsed = Dates.value(now() - t_start) / 1000
                rate    = n_done / elapsed
                eta     = round(Int, (total - n_done) / max(rate, 1e-3))
                println("  [$n_done/$total] α=$alpha  N=$N  g/g*=$g_ratio  t=$trial  ETA=$(eta)s")
            end
        end
    end
end

println("="^60)
println("Done. $n_done matrices saved to $DATA_DIR")
