"""
Demo sweep: cross-product of N × alpha × g_ratio conditions.

N       = {10, 100, 1000}
alpha   = {1.0, 1.5, 2.0}
g_ratio = {0.8, 1.0, 1.2}

27 conditions total. Each condition runs n_seeds=5 (reduced for speed).
Results land in research/n_dim/results/ under per-run timestamped folders.

Usage (from repo root):
    julia research/n_dim/src/demo_run.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

const N_VALUES       = [10, 100, 1000]
const ALPHA_VALUES   = [1.0, 1.5, 2.0]
const G_RATIO_VALUES = [0.8, 1.0, 1.2]
const N_SEEDS        = 5

conditions = [(N, alpha, g_ratio)
              for N       in N_VALUES
              for alpha   in ALPHA_VALUES
              for g_ratio in G_RATIO_VALUES]

n_total = length(conditions)
println("Demo sweep: $n_total conditions × $N_SEEDS seeds each")
println("="^60)

failed = Tuple[]

for (i, (N, alpha, g_ratio)) in enumerate(conditions)
    println("\n[$i/$n_total]  N=$N  alpha=$alpha  g_ratio=$g_ratio")
    try
        run_n_dim_sweep(N, alpha, g_ratio; n_seeds=N_SEEDS, verbose=true)
    catch e
        @warn "Condition ($N, $alpha, $g_ratio) failed" exception=e
        push!(failed, (N, alpha, g_ratio))
    end
end

println("\n" * "="^60)
if isempty(failed)
    println("All $n_total conditions completed successfully.")
else
    println("$(n_total - length(failed))/$n_total conditions succeeded.")
    println("Failed conditions:")
    for (N, alpha, g_ratio) in failed
        println("  N=$N  alpha=$alpha  g_ratio=$g_ratio")
    end
end
