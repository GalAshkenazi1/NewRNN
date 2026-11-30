"""
Fine-grained α sweep near the Gaussian limit: 462 conditions (7 Ns × 6 alphas × 11 g_ratios).

Alphas: [1.8, 1.85, 1.9, 1.925, 1.95, 1.975] — dense sampling between the
existing α=1.75 and α=2.0 grid points to resolve the transition toward
Gaussian (Central Limit Theorem) behavior.

Ns, g_ratios, GPU setup, and concurrency are identical to demo_run.jl:
  Ns     = [250, 315, 397, 500, 630, 794, 1000] (log-uniform in [250, 1000])
  g_ratio = 0.9–1.1 step 0.025 plus 0.9875/1.0125 (11 values)
  GPU for N ≥ 500, GPU_CONCURRENCY = 2

Results are saved to n_dim/results (shared with demo_run.jl output) so all
plotting scripts see old and new conditions together.

Usage (from repo root, inside tmux or with nohup):
    julia --project=. --threads 20 research/n_dim/src/run_alpha_fine_sweep.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates
using CUDA
using LinearAlgebra

const N_SEEDS       = 5
const RESULTS_DIR   = joinpath(@__DIR__, "..", "results")
const FAILED_DIR    = joinpath(RESULTS_DIR, "failed")
const TEMP_DIR      = joinpath(@__DIR__, "..", "temp")
const PROGRESS_FILE = joinpath(TEMP_DIR, "alpha_fine_sweep_progress.md")

# ===== g_ratio range: identical to demo_run.jl (11 values) =====

const G_RATIOS = sort(vcat(collect(0.9:0.025:1.1), [0.9875, 1.0125]))

# ===== 7×6×11 = 462 condition grid =====

const NS = [250, 315, 397, 500, 630, 794, 1000]

const ALPHAS = [1.8, 1.85, 1.9, 1.925, 1.95, 1.975]

const GPU_THRESHOLD   = 500
const GPU_CONCURRENCY = 2
const gpu_semaphore   = Base.Semaphore(GPU_CONCURRENCY)

# N innermost so GPU and CPU conditions interleave throughout the run
const ALL_CONDITIONS = Tuple{Int,Float64,Float64}[
    (N, a, g)
    for g in G_RATIOS
    for a in ALPHAS
    for N in NS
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
        "# α fine sweep progress (near Gaussian)",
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

# ===== Guard: only execute sweep when run as a script =====

if abspath(PROGRAM_FILE) == @__FILE__

    progress_lock = ReentrantLock()
    completed     = Tuple{Int, Float64, Float64, String, Float64}[]
    failed_list   = Tuple{Int, Float64, Float64, String}[]
    sweep_start   = Dates.now()

    println("α fine sweep (near Gaussian): $(length(ALL_CONDITIONS)) conditions × $N_SEEDS seeds each")
    println("Alphas: $ALPHAS")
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
            t0 = Dates.now()
            is_gpu = N >= GPU_THRESHOLD
            try
                if is_gpu
                    Base.acquire(gpu_semaphore)
                end
                try
                    run_n_dim_sweep(N, alpha, g_ratio;
                        n_seeds=N_SEEDS,
                        verbose=false,
                        use_gpu=is_gpu)
                    if is_gpu
                        GC.gc(true)
                        CUDA.reclaim()
                        println("  [N=$N α=$alpha g=$g_ratio] VRAM free: $(round(CUDA.free_memory()/1e6; digits=1)) MB")
                    end
                finally
                    if is_gpu
                        Base.release(gpu_semaphore)
                    end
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
        println("$(length(ALL_CONDITIONS) - n_failed)/$(length(ALL_CONDITIONS)) conditions succeeded.")
        for (N, alpha, g_ratio, _) in failed_list
            println("  N=$N  alpha=$alpha  g_ratio=$g_ratio")
        end
    end

    write_progress(completed, failed_list, sweep_start)
    println("Progress saved to: $PROGRESS_FILE")

end
