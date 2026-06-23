"""
N=1258 big-N sweep — resumable with JSON state file and auto-retry.

Runs 88 conditions: N=1258 × 8 alphas × 11 g_ratios.
State tracked in temp/big_n_1258_state.json:
  done      → skip always
  abandoned → skip (≥ MAX_ATTEMPTS failures)
  failed    → retry
  pending   → retry (set at launch start; survives a hard crash as a retry signal)

Designed to be launched multiple times by run_big_n_1258.sh; each launch is a
fresh Julia process (= fresh CUDA allocator), which is the natural recovery from
GPU OOM errors.

Usage (from repo root):
    julia --project=. --threads 20 research/n_dim/src/run_big_n_1258_sweep.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates
using CUDA
using JSON
using LinearAlgebra

const N_SEEDS         = 5
const RESULTS_DIR     = joinpath(@__DIR__, "..", "results")
const FAILED_DIR      = joinpath(RESULTS_DIR, "failed")
const TEMP_DIR        = joinpath(@__DIR__, "..", "temp")
const STATE_FILE      = joinpath(TEMP_DIR, "big_n_1258_state.json")
const PROGRESS_FILE   = joinpath(TEMP_DIR, "big_n_1258_progress.md")
const GPU_CONCURRENCY = 4
const MAX_ATTEMPTS    = 3
const gpu_semaphore   = Base.Semaphore(GPU_CONCURRENCY)

# ---------------------------------------------------------------------------
# Condition grid: N=1258 × 8 alphas × 11 g_ratios = 88 conditions
# ---------------------------------------------------------------------------

const ALPHAS   = [1.75, 1.8, 1.85, 1.9, 1.925, 1.95, 1.975, 2.0]
const G_RATIOS = sort(vcat(collect(0.9:0.025:1.1), [0.9875, 1.0125]))
const ALL_CONDITIONS = Tuple{Int,Float64,Float64}[
    (1258, alpha, g) for alpha in ALPHAS for g in G_RATIOS
]

# ---------------------------------------------------------------------------
# JSON state helpers — thread-safe via ReentrantLock + atomic write
# ---------------------------------------------------------------------------

const state_lock    = ReentrantLock()
const progress_lock = ReentrantLock()

function read_state(state_file::String)::Dict
    lock(state_lock) do
        isfile(state_file) ? JSON.parsefile(state_file) : Dict()
    end
end

function update_state!(state_file::String, N::Int, alpha::Float64, g_ratio::Float64,
                       status::String, attempts::Int, elapsed::Float64, error::String="")
    lock(state_lock) do
        state = isfile(state_file) ? JSON.parsefile(state_file) : Dict()
        key   = "$(N)_$(alpha)_$(g_ratio)"
        state[key] = Dict("status"    => status,
                          "attempts"  => attempts,
                          "elapsed_s" => round(Int, elapsed),
                          "error"     => error)
        tmp = state_file * ".tmp"
        open(tmp, "w") do f; JSON.print(f, state, 2); end
        mv(tmp, state_file; force=true)   # atomic replace — safe against hard kills
    end
end

function get_attempts(state_file::String, N::Int, alpha::Float64, g_ratio::Float64)::Int
    lock(state_lock) do
        state = isfile(state_file) ? JSON.parsefile(state_file) : Dict()
        key   = "$(N)_$(alpha)_$(g_ratio)"
        haskey(state, key) ? get(state[key], "attempts", 0) : 0
    end
end

# ---------------------------------------------------------------------------
# Progress writer
# ---------------------------------------------------------------------------

function write_progress(
    completed::Vector{Tuple{Int,Float64,Float64,String,Float64,Float64}},
    failed_list::Vector{Tuple{Int,Float64,Float64,String}},
    sweep_start::DateTime,
    n_to_run::Int
)
    n_done      = length(completed)
    elapsed_sec = Dates.value(Dates.now() - sweep_start) / 1000

    if !isempty(completed)
        avg_sec   = elapsed_sec / n_done
        remaining = (n_to_run - n_done) * avg_sec
        h = floor(Int, remaining / 3600)
        m = floor(Int, mod(remaining, 3600) / 60)
        eta_str = "$(h)h $(m)m"
    else
        eta_str = "—"
    end

    lines = String[
        "# big-N 1258 sweep progress",
        "",
        "_Updated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))_",
        "",
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        "| Conditions (this round) | $n_done / $n_to_run |",
        "| Failed (this round) | $(length(failed_list)) |",
        "| Elapsed | $(round(elapsed_sec/60; digits=1)) min |",
        "| ETA remaining | $eta_str |",
        "",
        "## Completed ($(n_done))",
        "",
        "| # | N | α | g/g* | result | time (s) | VRAM free (MB) |",
        "|---|---|---|---|---|---|---|",
    ]

    for (i, (N, alpha, g_ratio, status, t, vram)) in enumerate(completed)
        vram_str = vram > 0 ? string(round(Int, vram)) : "—"
        push!(lines, "| $i | $N | $alpha | $g_ratio | $status | $(round(Int, t)) | $vram_str |")
    end

    if !isempty(failed_list)
        push!(lines, ""); push!(lines, "## Failed"); push!(lines, "")
        for (N, alpha, g_ratio, err) in failed_list
            push!(lines, "- N=$N · α=$alpha · g/g*=$g_ratio — `$err`")
        end
    end

    open(PROGRESS_FILE, "w") do f; println(f, join(lines, "\n")); end
end

# ---------------------------------------------------------------------------
# Failed-run folder helpers  (same digit rounding as all prior sweep scripts)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if abspath(PROGRAM_FILE) == @__FILE__

    ensure_dir(TEMP_DIR)
    ensure_dir(RESULTS_DIR)

    # Determine which conditions to run this launch
    state = read_state(STATE_FILE)

    conditions_to_run = filter(ALL_CONDITIONS) do (N, alpha, g_ratio)
        key      = "$(N)_$(alpha)_$(g_ratio)"
        !haskey(state, key) && return true   # never attempted
        s        = state[key]["status"]
        attempts = get(state[key], "attempts", 0)
        s == "done"                          && return false
        attempts >= MAX_ATTEMPTS             && return false  # abandoned
        return true  # failed or pending — retry
    end

    n_total  = length(ALL_CONDITIONS)
    n_to_run = length(conditions_to_run)
    n_done_prior = count(ALL_CONDITIONS) do (N, alpha, g_ratio)
        key = "$(N)_$(alpha)_$(g_ratio)"
        haskey(state, key) && state[key]["status"] == "done"
    end

    println("big-N 1258 sweep")
    println("Total conditions   : $n_total")
    println("Done from prior run: $n_done_prior")
    println("This launch        : $n_to_run conditions to run")
    println("GPU_CONCURRENCY    : $GPU_CONCURRENCY")
    println("Threads available  : $(Threads.nthreads())")
    println("State file         : $STATE_FILE")
    println("="^60)

    # Mark all to-run conditions as pending now (preserves attempt count).
    # If this Julia process hard-crashes before updating a condition, the
    # "pending" status on the next launch signals that it needs to be retried.
    for (N, alpha, g_ratio) in conditions_to_run
        prev = get_attempts(STATE_FILE, N, alpha, g_ratio)
        update_state!(STATE_FILE, N, alpha, g_ratio, "pending", prev, 0.0)
    end

    completed   = Tuple{Int,Float64,Float64,String,Float64,Float64}[]
    failed_list = Tuple{Int,Float64,Float64,String}[]
    sweep_start = Dates.now()

    write_progress(completed, failed_list, sweep_start, n_to_run)

    println("Warming up CUDA context...")
    LinearAlgebra.qr!(CUDA.CuArray(rand(Float64, 10, 10)))
    CUDA.synchronize()
    println("CUDA warmup complete.")

    @sync for (N, alpha, g_ratio) in conditions_to_run
        Threads.@spawn begin
            t0            = Dates.now()
            prev_attempts = get_attempts(STATE_FILE, N, alpha, g_ratio)
            vram_free_mb  = 0.0
            try
                Base.acquire(gpu_semaphore)
                try
                    run_n_dim_sweep(N, alpha, g_ratio;
                        n_seeds      = N_SEEDS,
                        verbose      = false,
                        use_gpu      = true,
                        output_dir   = RESULTS_DIR)
                finally
                    # finally runs on BOTH success and OOM failure.
                    # Cleans up the failed condition's CuArrays before releasing
                    # the semaphore so the next condition starts with a clean pool.
                    GC.gc(true)
                    CUDA.reclaim()
                    vram_free_mb = CUDA.free_memory() / 1e6
                    println("  [N=$N α=$alpha g=$g_ratio] VRAM free: $(round(vram_free_mb; digits=1)) MB")
                    Base.release(gpu_semaphore)
                end
                # Execution reaches here only if run_n_dim_sweep succeeded
                elapsed = Dates.value(Dates.now() - t0) / 1000
                update_state!(STATE_FILE, N, alpha, g_ratio, "done", prev_attempts + 1, elapsed)
                lock(progress_lock) do
                    push!(completed, (N, alpha, g_ratio, "✓", elapsed, vram_free_mb))
                    write_progress(completed, failed_list, sweep_start, n_to_run)
                end
            catch e
                elapsed      = Dates.value(Dates.now() - t0) / 1000
                err_str      = string(e)[1:min(120, length(string(e)))]
                new_attempts = prev_attempts + 1
                status       = new_attempts >= MAX_ATTEMPTS ? "abandoned" : "failed"
                @warn "Condition ($N, $alpha, $g_ratio) → $status (attempt $new_attempts)" exception=e
                update_state!(STATE_FILE, N, alpha, g_ratio, status, new_attempts, elapsed, err_str)
                move_to_failed(N, alpha, g_ratio)
                lock(progress_lock) do
                    push!(failed_list, (N, alpha, g_ratio, err_str))
                    push!(completed,   (N, alpha, g_ratio, "✗", elapsed, 0.0))
                    write_progress(completed, failed_list, sweep_start, n_to_run)
                end
            end
        end
    end

    # Final state summary (read the JSON, not just this round's in-memory lists)
    final_state       = read_state(STATE_FILE)
    n_done_f          = count(v -> get(v, "status", "") == "done",      values(final_state))
    n_failed_f        = count(v -> get(v, "status", "") == "failed",    values(final_state))
    n_pending_f       = count(v -> get(v, "status", "") == "pending",   values(final_state))
    n_abandoned_f     = count(v -> get(v, "status", "") == "abandoned", values(final_state))

    println("\n" * "="^60)
    println("Round complete.")
    println("  done=$n_done_f  failed=$n_failed_f  pending=$n_pending_f  abandoned=$n_abandoned_f  total=$n_total")
    # Bash orchestrator parses this exact line with grep "^SWEEP_STATUS"
    println("SWEEP_STATUS done=$(n_done_f) pending=$(n_pending_f) failed=$(n_failed_f) abandoned=$(n_abandoned_f) total=$(n_total)")

    write_progress(completed, failed_list, sweep_start, n_to_run)
    println("Progress saved to: $PROGRESS_FILE")

end
