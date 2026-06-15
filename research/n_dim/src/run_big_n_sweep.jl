"""
Big-N sweep: for each (N, alpha, g_ratio) condition, run the N_SEEDS seed
realizations CONCURRENTLY on the GPU ("parallelism inside a run") rather than
running many small conditions concurrently (as demo_run.jl does).

At N >> 1000, per-step cost (qr!, mul!, Jacobian) grows ~O(N^3), so few
conditions are computationally affordable — but each condition's N_SEEDS=5
seeds fit comfortably in VRAM together (e.g. ~970MB/seed at N=5000), so they
run as concurrent tasks bounded by a VRAM-aware semaphore.

GPU-only (use_gpu=true always); save_trajectory=false always (360MB/seed at
N=5000 isn't worth persisting by default). Conditions are processed
sequentially since the GPU is already saturated by within-seed concurrency.
A sequential CUDA warmup runs before any concurrent GPU access. Failed
conditions have their (partial) results folder moved automatically to
results/failed/.

Usage (from repo root, inside tmux or with nohup):
    julia --project=. --threads 8 research/n_dim/src/run_big_n_sweep.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates
using CUDA
using LinearAlgebra

const N_SEEDS       = 5
const RESULTS_DIR   = joinpath(@__DIR__, "..", "results")
const FAILED_DIR    = joinpath(RESULTS_DIR, "failed")
const TEMP_DIR      = joinpath(@__DIR__, "..", "temp")
const PROGRESS_FILE = joinpath(TEMP_DIR, "big_n_sweep_progress.md")

# ===== Simulation parameters (must match run_single_seed's internals) =====

const T_SIMULATION = 10_000
const WARMUP_T     = 1_000
const T_RECORD     = T_SIMULATION - WARMUP_T  # 9000

# ===== VRAM-aware seed concurrency =====

const VRAM_BUDGET_MB      = 12_000  # leave ~4GB headroom on a 16GB card
const QR_WORKSPACE_FACTOR = 1.4     # CUSOLVER.geqrf! workspace buffer overhead, scales with N

# Per-seed GPU footprint: W, W_buffer, J (3 N×N matrices) + trajectory recorder
# (N x T_record), inflated by QR_WORKSPACE_FACTOR for cuSOLVER's geqrf!
# workspace buffer (not captured by the raw array sizes).
per_seed_mb(N::Int, T_record::Int=T_RECORD) = (3 * N^2 + N * T_record) * 8 / 1e6 * QR_WORKSPACE_FACTOR

# ===== Condition grid (small — N >> 1000 is computationally expensive) =====
# See big_n_sweep_test_report.md: N=5000 fails with CUDA_ERROR_LAUNCH_TIMEOUT
# (a per-kernel-launch watchdog on this GPU, not VRAM) — capped at N=3500
# until a follow-up probe finds the actual cutoff between 3500 and 5000.
# Expected wall time (N_SEEDS=5): ~14min, ~52min, ~3.5h respectively (~4.3h total).

const ALL_CONDITIONS = Tuple{Int,Float64,Float64}[
    (1000, 1.5, 1.0),
    (2000, 1.5, 1.0),
    (3500, 1.5, 1.0),
]

# ===== Progress writer =====

function write_progress(
    completed::Vector{Tuple{Int, Float64, Float64, String, Float64}},
    failed_list::Vector{Tuple{Int, Float64, Float64, String}},
    sweep_start::DateTime
)
    n_total  = length(ALL_CONDITIONS)
    n_done   = length(completed)
    elapsed_sec = Dates.value(Dates.now() - sweep_start) / 1000

    if !isempty(completed)
        avg_sec   = elapsed_sec / length(completed)
        remaining = (n_total - n_done) * avg_sec
        h = floor(Int, remaining / 3600)
        m = floor(Int, mod(remaining, 3600) / 60)
        eta_str = "$(h)h $(m)m"
    else
        eta_str = "—"
    end

    elapsed_min = round(elapsed_sec / 60; digits=1)

    lines = String[
        "# n\\_dim big-N sweep progress",
        "",
        "_Updated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))_",
        "",
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        "| Conditions | $n_done / $n_total |",
        "| Failed | $(length(failed_list)) |",
        "| Elapsed (this run) | $(elapsed_min) min |",
        "| ETA remaining | $eta_str |",
        "",
        "## Completed ($(n_done))",
        "",
        "| # | N | α | g/g* | result | time (s) |",
        "|---|---|---|---|---|---|",
    ]

    for (i, (N, alpha, g_ratio, status, t)) in enumerate(completed)
        t_str = string(round(Int, t))
        push!(lines, "| $i | $N | $alpha | $g_ratio | $status | $t_str |")
    end

    if !isempty(failed_list)
        push!(lines, "")
        push!(lines, "## Failed")
        push!(lines, "")
        for (N, alpha, g_ratio, err) in failed_list
            push!(lines, "- N=$N · α=$alpha · g/g*=$g_ratio — `$err`")
        end
    end

    open(PROGRESS_FILE, "w") do f
        println(f, join(lines, "\n"))
    end
end

# ===== Failed-run handling =====

function find_run_folder(N::Int, alpha::Float64, g_ratio::Float64)
    alpha_str   = replace(string(round(alpha;   digits=2)), "." => "-")
    g_ratio_str = replace(string(round(g_ratio; digits=2)), "." => "-")
    prefix = "run_$(N)_$(alpha_str)_$(g_ratio_str)_"

    isdir(RESULTS_DIR) || return nothing
    matches = filter(d -> startswith(d, prefix), readdir(RESULTS_DIR))
    isempty(matches) && return nothing

    full_paths = joinpath.(RESULTS_DIR, matches)
    return full_paths[argmax(mtime.(full_paths))]
end

function move_to_failed(N::Int, alpha::Float64, g_ratio::Float64)::Nothing
    run_folder = find_run_folder(N, alpha, g_ratio)
    run_folder === nothing && return nothing

    ensure_dir(FAILED_DIR)
    dest = joinpath(FAILED_DIR, basename(run_folder))
    mv(run_folder, dest; force=true)
    return nothing
end

# ===== Core: run one condition with seed-level GPU concurrency =====

"""
    run_big_n_sweep(N, alpha, g_ratio; n_seeds=N_SEEDS, output_dir=RESULTS_DIR)::String

Run one (N, alpha, g_ratio) condition: the `n_seeds` realizations execute as
concurrent tasks on the GPU, bounded by a VRAM-aware semaphore
(`per_seed_mb`). Aggregation/output mirrors `run_n_dim_sweep` (results_by_seed.csv,
results_aggregated.json, run_config.json).
"""
function run_big_n_sweep(
    N::Int,
    alpha::Float64,
    g_ratio::Float64;
    n_seeds::Int=N_SEEDS,
    output_dir::String=RESULTS_DIR
)::String
    run_folder = create_run_folder(N, alpha, g_ratio, output_dir)
    println("Run folder: $run_folder")

    # Pre-generate all seeds BEFORE any Random.seed!() call
    seeds = rand(UInt32, n_seeds)

    concurrency = clamp(floor(Int, VRAM_BUDGET_MB / per_seed_mb(N)), 1, n_seeds)
    sem = Base.Semaphore(concurrency)
    println("Seed concurrency for N=$N: $concurrency / $n_seeds (per-seed ~$(round(per_seed_mb(N); digits=1)) MB)")

    start_time = Dates.now()

    results_by_seed = Vector{Dict}(undef, n_seeds)
    @sync for seed_idx in 1:n_seeds
        Threads.@spawn begin
            Base.acquire(sem)
            try
                results_by_seed[seed_idx] = run_single_seed(N, alpha, g_ratio, seeds[seed_idx], seed_idx, run_folder, true, false)
            finally
                Base.release(sem)
            end
        end
    end

    results_by_seed_vec = Dict[results_by_seed[i] for i in 1:n_seeds]

    # ===== Save per-seed results to CSV =====
    csv_data = hcat(
        [r["seed_index"] for r in results_by_seed_vec],
        [r["seed_value"] for r in results_by_seed_vec],
        [r["g_critical"] for r in results_by_seed_vec],
        [r["d_ky"] for r in results_by_seed_vec],
        [r["slow_count"] for r in results_by_seed_vec],
        [r["pr"] for r in results_by_seed_vec],
        [r["pr_n"] for r in results_by_seed_vec],
        [r["svca"] for r in results_by_seed_vec],
        [r["d_2nn"] for r in results_by_seed_vec]
    )
    headers = ["seed_index", "seed_value", "g_critical", "d_ky", "slow_count", "pr", "pr_n", "svca", "d_2nn"]
    save_csv(joinpath(run_folder, "results_by_seed.csv"), csv_data, headers)

    # ===== Aggregated statistics =====
    aggregated = compute_aggregated_stats(results_by_seed_vec)
    save_json(joinpath(run_folder, "results_aggregated.json"), aggregated)

    # ===== Run configuration (metadata) =====
    elapsed_sec = Int(round(Dates.value(Dates.now() - start_time) / 1000))
    per_seed_status = [Dict("success" => true, "error" => nothing) for _ in 1:n_seeds]

    run_config = Dict(
        "run_timestamp" => Dates.format(start_time, "yyyy-mm-ddTHH:MM:SSZ"),
        "params" => Dict(
            "N" => N,
            "alpha" => alpha,
            "g_ratio" => g_ratio
        ),
        "simulation_params" => Dict(
            "T" => T_SIMULATION,
            "warmup_T" => WARMUP_T,
            "dynamics_model" => "discrete_post_activation",
            "activation_function" => "tanh",
            "weight_distribution" => "symmetric_alpha_stable"
        ),
        "seed_values" => [Int(s) for s in seeds],
        "g_critical_per_seed" => [r["g_critical"] for r in results_by_seed_vec],
        "per_seed_status" => per_seed_status,
        "overall_success" => true,
        "runtime_seconds" => elapsed_sec,
        "total_seeds" => n_seeds,
        "successful_seeds" => n_seeds,
        "save_trajectory" => false,
        "seed_concurrency" => concurrency
    )
    save_json(joinpath(run_folder, "run_config.json"), run_config)

    println("Run complete: $run_folder ($(elapsed_sec)s)")
    return run_folder
end

# ===== Guard: only execute sweep when run as a script =====

if abspath(PROGRAM_FILE) == @__FILE__

    completed   = Tuple{Int, Float64, Float64, String, Float64}[]
    failed_list = Tuple{Int, Float64, Float64, String}[]
    sweep_start = Dates.now()

    println("Big-N sweep: $(length(ALL_CONDITIONS)) conditions × $N_SEEDS seeds each (seed-level GPU concurrency)")
    println("Threads available: $(Threads.nthreads())")
    println("Progress file: $PROGRESS_FILE")
    println("="^60)

    ensure_dir(TEMP_DIR)
    write_progress(completed, failed_list, sweep_start)

    # Sequential CUDA warmup: force context init + qr! JIT compilation before
    # any concurrent GPU access begins, to avoid first-use compilation races.
    println("Warming up CUDA context...")
    LinearAlgebra.qr!(CUDA.CuArray(rand(Float64, 10, 10)))
    CUDA.synchronize()
    println("CUDA warmup complete.")

    for (N, alpha, g_ratio) in ALL_CONDITIONS
        t0 = Dates.now()
        try
            run_big_n_sweep(N, alpha, g_ratio; n_seeds=N_SEEDS)
            # Full GC clears any garbage accumulated across this condition's
            # seeds (and cuSOLVER/cuBLAS handle caches) before the next
            # condition runs.
            GC.gc(true)
            CUDA.reclaim()
            println("  [N=$N α=$alpha g=$g_ratio] VRAM free: $(round(CUDA.free_memory()/1e6; digits=1)) MB")
            elapsed = Dates.value(Dates.now() - t0) / 1000
            push!(completed, (N, alpha, g_ratio, "✓", elapsed))
            write_progress(completed, failed_list, sweep_start)
        catch e
            elapsed = Dates.value(Dates.now() - t0) / 1000
            err_str = string(e)[1:min(80, length(string(e)))]
            @warn "Condition ($N, $alpha, $g_ratio) failed" exception=e
            move_to_failed(N, alpha, g_ratio)
            push!(failed_list, (N, alpha, g_ratio, err_str))
            push!(completed, (N, alpha, g_ratio, "✗", elapsed))
            write_progress(completed, failed_list, sweep_start)
        end
    end

    # ===== Final summary =====

    n_failed = length(failed_list)
    println("\n" * "="^60)
    if n_failed == 0
        println("All $(length(ALL_CONDITIONS)) conditions completed successfully.")
    else
        println("$(length(ALL_CONDITIONS) - n_failed)/$(length(ALL_CONDITIONS)) conditions succeeded.")
        for (N, alpha, g_ratio, _) in failed_list
            println("  N=$N  alpha=$alpha  g_ratio=$g_ratio")
        end
    end

    write_progress(completed, failed_list, sweep_start)
    println("Progress saved to: $PROGRESS_FILE")

end
