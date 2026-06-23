"""
Benchmark run_big_n_sweep's seed-level concurrency at N=1000: compare wall
time for n_seeds=3 run concurrently against the sequential single-seed
baseline (from bench_big_n.jl) to check whether concurrency actually
shortens wall time or whether the GPU is already saturated by one seed.

Usage:
    julia --project=. --threads 8 research/n_dim/src/bench_concurrency.jl
"""

include(joinpath(@__DIR__, "run_big_n_sweep.jl"))

using Dates

println("="^60)
println("Concurrency benchmark: N=1000, n_seeds=3")

GC.gc(true)
CUDA.reclaim()
free_before = CUDA.free_memory() / 1e6

t0 = Dates.now()
run_folder = run_big_n_sweep(1000, 1.5, 1.0; n_seeds=3, output_dir=mktempdir())
elapsed = Dates.value(Dates.now() - t0) / 1000

GC.gc(true)
CUDA.reclaim()
free_after = CUDA.free_memory() / 1e6

println("Concurrent (n_seeds=3) wall time: $(round(elapsed; digits=1))s")
println("VRAM free before=$(round(free_before;digits=0))MB after=$(round(free_after;digits=0))MB")
println("Sequential baseline (3 x single-seed @ N=1000): ~$(round(3*221.8; digits=1))s")
println("Speedup: $(round(3*221.8/elapsed; digits=2))x")
