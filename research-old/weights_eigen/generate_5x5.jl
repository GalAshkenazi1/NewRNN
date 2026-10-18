"""
Generate pooled eigenvalue data for the 5×5 (α × g_ratio) grid.

For each (alpha, g_ratio), samples N_TRIALS weight matrices, pools all N×n_trials
eigenvalues into a single .npz file. One file per condition → easy Python loading.

Grid:
  alpha    : [0.5, 1.0, 1.5, 1.8, 2.0]
  g_ratio  : [0.95, 0.98, 1.0, 1.02, 1.05]  (multiples of g*)
  n_trials : 3 (pooled per file)

N is set via the N_SIZE environment variable (default 2000):
  julia --project=. research/weights_eigen/generate_5x5.jl          # N=2000
  N_SIZE=300 julia --project=. research/weights_eigen/generate_5x5.jl  # smoke test

Output: research/weights_eigen/data_5x5/eigen_a{alpha}_gr{g_ratio}.npz
"""

using HeavyRNN
using LinearAlgebra
using NPZ
using Dates

const ALPHAS   = [0.5, 1.0, 1.5, 1.8, 2.0]
const G_RATIOS = [0.95, 0.98, 1.0, 1.02, 1.05]
const N        = parse(Int, get(ENV, "N_SIZE", "2000"))
const N_TRIALS = 3
const DATA_DIR = joinpath(@__DIR__, "data_5x5")

mkpath(DATA_DIR)

total   = length(ALPHAS) * length(G_RATIOS)
n_done  = 0
t_start = now()

println("5×5 eigenvalue generation")
println("  N=$N  n_trials=$N_TRIALS")
println("  Grid: $(length(ALPHAS)) α × $(length(G_RATIOS)) g/g* = $total conditions")
println("  Output: $DATA_DIR")
println("="^60)

for alpha in ALPHAS
    # predict_critical_gain is expensive (100k samples); compute once per alpha
    print("  α=$alpha  computing g* ...")
    g_star   = predict_critical_gain(N, alpha)
    println("  g*=$(round(g_star; digits=5))")

    sampler! = make_symmetric_stable_sampler(alpha)
    W        = zeros(Float64, N, N)

    for g_ratio in G_RATIOS
        alpha_str   = replace(string(round(alpha;   digits=4)), "." => "-")
        g_ratio_str = replace(string(round(g_ratio; digits=4)), "." => "-")
        fname = joinpath(DATA_DIR, "eigen_a$(alpha_str)_gr$(g_ratio_str).npz")

        if isfile(fname)
            global n_done += 1
            elapsed = Dates.value(now() - t_start) / 1000
            println("  [$n_done/$total] α=$alpha  g/g*=$g_ratio  [skip — exists]  $(round(elapsed; digits=1))s")
            continue
        end

        re_all = Float64[]
        im_all = Float64[]

        for _ in 1:N_TRIALS
            sampler!(W, N, g_ratio * g_star)
            for ev in eigvals(W)
                push!(re_all, real(ev))
                push!(im_all, imag(ev))
            end
        end

        npzwrite(fname, Dict(
            "re"       => re_all,
            "im"       => im_all,
            "g_star"   => g_star,
            "N"        => N,
            "alpha"    => alpha,
            "g_ratio"  => g_ratio,
            "n_trials" => N_TRIALS,
        ))

        global n_done += 1
        elapsed = Dates.value(now() - t_start) / 1000
        rate    = n_done / elapsed
        eta     = round(Int, (total - n_done) / max(rate, 1e-3))
        println("  [$n_done/$total] α=$alpha  g/g*=$g_ratio  saved  $(round(elapsed; digits=1))s elapsed  ETA=$(eta)s")
    end
end

println("="^60)
println("Done. $n_done conditions saved to $DATA_DIR")
