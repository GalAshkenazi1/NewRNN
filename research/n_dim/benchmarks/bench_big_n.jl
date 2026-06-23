"""
Benchmark run_single_seed runtime (GPU) across a range of N, to size the
big-N sweep's condition grid and per-seed concurrency.

Usage:
    julia --project=. --threads 8 research/n_dim/src/bench_big_n.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates
using CUDA
using LinearAlgebra

const BENCH_NS = [1000, 2000, 3500, 5000]
const TMP_DIR = mktempdir()

println("Warming up CUDA context...")
LinearAlgebra.qr!(CUDA.CuArray(rand(Float64, 10, 10)))
CUDA.synchronize()
println("CUDA warmup complete.")
println("="^60)

for N in BENCH_NS
    run_folder = joinpath(TMP_DIR, "run_$N")
    ensure_dir(run_folder)
    seed = rand(UInt32)

    GC.gc(true)
    CUDA.reclaim()
    free_before = CUDA.free_memory() / 1e6

    t0 = Dates.now()
    try
        result = run_single_seed(N, 1.5, 1.0, seed, 1, run_folder, true, false)
        elapsed = Dates.value(Dates.now() - t0) / 1000
        GC.gc(true)
        CUDA.reclaim()
        free_after = CUDA.free_memory() / 1e6
        println("N=$N: $(round(elapsed; digits=1))s  |  d_ky=$(round(result["d_ky"]; digits=3))  |  VRAM free before=$(round(free_before;digits=0))MB after=$(round(free_after;digits=0))MB")
    catch e
        elapsed = Dates.value(Dates.now() - t0) / 1000
        println("N=$N: FAILED after $(round(elapsed; digits=1))s -- $e")
    end
    println("-"^60)
end
