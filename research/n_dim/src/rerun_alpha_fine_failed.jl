"""
Rerun the 174 failed conditions from run_alpha_fine_sweep.jl.

All failures were GPU OOM / cuSOLVER internal errors caused by VRAM pool
accumulation over a long run. A fresh Julia process gives a clean CUDA context.
GPU_CONCURRENCY is kept at 2 (same as original sweep).

Usage (from repo root, inside tmux):
    julia --project=. --threads 20 research/n_dim/src/rerun_alpha_fine_failed.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates
using CUDA
using LinearAlgebra

const N_SEEDS         = 5
const RESULTS_DIR     = joinpath(@__DIR__, "..", "results")
const FAILED_DIR      = joinpath(RESULTS_DIR, "failed")
const TEMP_DIR        = joinpath(@__DIR__, "..", "temp")
const PROGRESS_FILE   = joinpath(TEMP_DIR, "alpha_fine_rerun_progress.md")
const GPU_THRESHOLD   = 500
const GPU_CONCURRENCY = 2
const gpu_semaphore   = Base.Semaphore(GPU_CONCURRENCY)

const ALL_CONDITIONS = Tuple{Int,Float64,Float64}[
    (500, 1.8, 0.925),
    (500, 1.8, 0.95),
    (500, 1.8, 0.975),
    (500, 1.8, 0.9875),
    (500, 1.8, 1.0),
    (500, 1.8, 1.0125),
    (500, 1.85, 0.95),
    (500, 1.85, 0.975),
    (500, 1.85, 1.0),
    (500, 1.85, 1.0125),
    (500, 1.85, 1.025),
    (500, 1.85, 1.05),
    (500, 1.85, 1.075),
    (500, 1.9, 0.95),
    (500, 1.9, 0.975),
    (500, 1.9, 0.9875),
    (500, 1.9, 1.0),
    (500, 1.9, 1.025),
    (500, 1.9, 1.1),
    (500, 1.925, 0.9),
    (500, 1.925, 0.925),
    (500, 1.925, 0.95),
    (500, 1.925, 0.975),
    (500, 1.925, 0.9875),
    (500, 1.925, 1.0),
    (500, 1.925, 1.0125),
    (500, 1.925, 1.025),
    (500, 1.925, 1.075),
    (500, 1.925, 1.1),
    (500, 1.95, 0.9),
    (500, 1.95, 0.925),
    (500, 1.95, 0.95),
    (500, 1.95, 0.975),
    (500, 1.95, 0.9875),
    (500, 1.95, 1.0),
    (500, 1.95, 1.0125),
    (500, 1.95, 1.025),
    (500, 1.95, 1.05),
    (500, 1.95, 1.075),
    (500, 1.975, 0.925),
    (500, 1.975, 0.95),
    (500, 1.975, 0.9875),
    (500, 1.975, 1.0),
    (500, 1.975, 1.025),
    (500, 1.975, 1.1),
    (630, 1.8, 0.925),
    (630, 1.8, 0.975),
    (630, 1.8, 0.9875),
    (630, 1.8, 1.0),
    (630, 1.8, 1.0125),
    (630, 1.8, 1.025),
    (630, 1.8, 1.05),
    (630, 1.8, 1.075),
    (630, 1.85, 0.95),
    (630, 1.85, 0.975),
    (630, 1.85, 0.9875),
    (630, 1.85, 1.0),
    (630, 1.85, 1.0125),
    (630, 1.85, 1.025),
    (630, 1.85, 1.05),
    (630, 1.85, 1.075),
    (630, 1.9, 0.925),
    (630, 1.9, 0.95),
    (630, 1.9, 0.975),
    (630, 1.9, 0.9875),
    (630, 1.9, 1.0125),
    (630, 1.9, 1.05),
    (630, 1.9, 1.075),
    (630, 1.925, 0.95),
    (630, 1.925, 0.975),
    (630, 1.925, 0.9875),
    (630, 1.925, 1.0),
    (630, 1.925, 1.0125),
    (630, 1.925, 1.025),
    (630, 1.925, 1.05),
    (630, 1.925, 1.075),
    (630, 1.95, 0.95),
    (630, 1.95, 0.975),
    (630, 1.95, 0.9875),
    (630, 1.95, 1.0125),
    (630, 1.95, 1.05),
    (630, 1.975, 0.9),
    (630, 1.975, 0.925),
    (630, 1.975, 0.975),
    (630, 1.975, 0.9875),
    (630, 1.975, 1.0),
    (630, 1.975, 1.0125),
    (630, 1.975, 1.025),
    (630, 1.975, 1.05),
    (794, 1.8, 0.925),
    (794, 1.8, 0.95),
    (794, 1.8, 0.975),
    (794, 1.8, 0.9875),
    (794, 1.8, 1.0),
    (794, 1.8, 1.0125),
    (794, 1.8, 1.05),
    (794, 1.8, 1.075),
    (794, 1.85, 0.925),
    (794, 1.85, 0.95),
    (794, 1.85, 0.975),
    (794, 1.85, 0.9875),
    (794, 1.85, 1.0),
    (794, 1.85, 1.0125),
    (794, 1.85, 1.025),
    (794, 1.85, 1.075),
    (794, 1.9, 0.95),
    (794, 1.9, 0.975),
    (794, 1.9, 0.9875),
    (794, 1.9, 1.0),
    (794, 1.9, 1.0125),
    (794, 1.9, 1.025),
    (794, 1.9, 1.075),
    (794, 1.9, 1.1),
    (794, 1.925, 0.925),
    (794, 1.925, 0.95),
    (794, 1.925, 0.975),
    (794, 1.925, 0.9875),
    (794, 1.925, 1.025),
    (794, 1.925, 1.05),
    (794, 1.925, 1.1),
    (794, 1.95, 0.925),
    (794, 1.95, 0.95),
    (794, 1.95, 0.975),
    (794, 1.95, 0.9875),
    (794, 1.95, 1.0),
    (794, 1.95, 1.0125),
    (794, 1.95, 1.025),
    (794, 1.95, 1.075),
    (794, 1.975, 0.95),
    (794, 1.975, 0.975),
    (794, 1.975, 0.9875),
    (794, 1.975, 1.0),
    (794, 1.975, 1.0125),
    (794, 1.975, 1.025),
    (1000, 1.8, 0.925),
    (1000, 1.8, 0.95),
    (1000, 1.8, 0.975),
    (1000, 1.8, 0.9875),
    (1000, 1.8, 1.0),
    (1000, 1.8, 1.0125),
    (1000, 1.8, 1.1),
    (1000, 1.85, 0.975),
    (1000, 1.85, 0.9875),
    (1000, 1.85, 1.0),
    (1000, 1.85, 1.0125),
    (1000, 1.85, 1.025),
    (1000, 1.85, 1.05),
    (1000, 1.85, 1.075),
    (1000, 1.9, 0.95),
    (1000, 1.9, 0.975),
    (1000, 1.9, 0.9875),
    (1000, 1.9, 1.0),
    (1000, 1.9, 1.0125),
    (1000, 1.9, 1.025),
    (1000, 1.9, 1.075),
    (1000, 1.925, 0.9875),
    (1000, 1.925, 1.0),
    (1000, 1.925, 1.0125),
    (1000, 1.925, 1.025),
    (1000, 1.925, 1.1),
    (1000, 1.95, 0.95),
    (1000, 1.95, 0.975),
    (1000, 1.95, 1.0),
    (1000, 1.95, 1.0125),
    (1000, 1.95, 1.025),
    (1000, 1.95, 1.075),
    (1000, 1.975, 0.9),
    (1000, 1.975, 0.925),
    (1000, 1.975, 0.95),
    (1000, 1.975, 0.975),
    (1000, 1.975, 0.9875),
    (1000, 1.975, 1.0),
    (1000, 1.975, 1.025),
    (1000, 1.975, 1.05),
]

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

    lines = String[
        "# α fine sweep rerun progress",
        "",
        "_Updated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))_",
        "",
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        "| Conditions | $n_done / $n_total |",
        "| Failed | $(length(failed_list)) |",
        "| Elapsed | $(round(elapsed_sec/60; digits=1)) min |",
        "| ETA remaining | $eta_str |",
        "",
        "## Completed ($(n_done))",
        "",
        "| # | N | α | g/g* | result | time (s) |",
        "|---|---|---|---|---|---|",
    ]

    for (i, (N, alpha, g_ratio, status, t)) in enumerate(completed)
        push!(lines, "| $i | $N | $alpha | $g_ratio | $status | $(round(Int, t)) |")
    end

    if !isempty(failed_list)
        push!(lines, ""); push!(lines, "## Failed"); push!(lines, "")
        for (N, alpha, g_ratio, err) in failed_list
            push!(lines, "- N=$N · α=$alpha · g/g*=$g_ratio — `$err`")
        end
    end

    open(PROGRESS_FILE, "w") do f; println(f, join(lines, "\n")); end
end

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

if abspath(PROGRAM_FILE) == @__FILE__

    progress_lock = ReentrantLock()
    completed     = Tuple{Int, Float64, Float64, String, Float64}[]
    failed_list   = Tuple{Int, Float64, Float64, String}[]
    sweep_start   = Dates.now()

    println("α fine sweep rerun: $(length(ALL_CONDITIONS)) failed conditions")
    println("Threads available: $(Threads.nthreads())")
    println("Progress file: $PROGRESS_FILE")
    println("="^60)

    ensure_dir(TEMP_DIR)
    write_progress(completed, failed_list, sweep_start)

    println("Warming up CUDA context...")
    LinearAlgebra.qr!(CUDA.CuArray(rand(Float64, 10, 10)))
    CUDA.synchronize()
    println("CUDA warmup complete.")

    @sync for (N, alpha, g_ratio) in ALL_CONDITIONS
        Threads.@spawn begin
            t0     = Dates.now()
            is_gpu = N >= GPU_THRESHOLD
            try
                if is_gpu; Base.acquire(gpu_semaphore); end
                try
                    run_n_dim_sweep(N, alpha, g_ratio;
                        n_seeds=N_SEEDS, verbose=false, use_gpu=is_gpu)
                    if is_gpu
                        GC.gc(true)
                        CUDA.reclaim()
                        println("  [N=$N α=$alpha g=$g_ratio] VRAM free: $(round(CUDA.free_memory()/1e6; digits=1)) MB")
                    end
                finally
                    if is_gpu; Base.release(gpu_semaphore); end
                end
                elapsed = Dates.value(Dates.now() - t0) / 1000
                lock(progress_lock) do
                    push!(completed, (N, alpha, g_ratio, "✓", elapsed))
                    write_progress(completed, failed_list, sweep_start)
                end
            catch e
                elapsed = Dates.value(Dates.now() - t0) / 1000
                err_str = string(e)[1:min(80, length(string(e)))]
                @warn "Condition ($N, $alpha, $g_ratio) failed" exception=e
                move_to_failed(N, alpha, g_ratio)
                lock(progress_lock) do
                    push!(failed_list, (N, alpha, g_ratio, err_str))
                    push!(completed, (N, alpha, g_ratio, "✗", elapsed))
                    write_progress(completed, failed_list, sweep_start)
                end
            end
        end
    end

    n_failed = length(failed_list)
    println("\n" * "="^60)
    if n_failed == 0
        println("All $(length(ALL_CONDITIONS)) conditions completed successfully.")
    else
        println("$(length(ALL_CONDITIONS) - n_failed)/$(length(ALL_CONDITIONS)) succeeded.")
        for (N, alpha, g_ratio, _) in failed_list
            println("  N=$N  alpha=$alpha  g_ratio=$g_ratio")
        end
    end

    write_progress(completed, failed_list, sweep_start)
    println("Progress saved to: $PROGRESS_FILE")
end
