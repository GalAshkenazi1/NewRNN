"""
Expanded sweep: remaining 98 conditions from the 5×5×5 grid.

Full grid:
  N       = {10, 32, 100, 316, 1000}
  alpha   = {1.0, 1.25, 1.5, 1.75, 2.0}
  g_ratio = {0.5, 0.8, 1.0, 1.2, 2.0}

Already completed in first demo (excluded here, hard-coded):
  N       = {10, 100, 1000}
  alpha   = {1.0, 1.5, 2.0}
  g_ratio = {0.8, 1.0, 1.2}

Remaining: 125 - 27 = 98 conditions. Each runs n_seeds=5.
Conditions run in parallel via @sync / Threads.@spawn (dynamic scheduling).
Results land in research/n_dim/results/ under per-run timestamped folders.
Progress is written to research/n_dim/sweep_progress.md after every completion.

Usage (from repo root):
    julia --threads 20 research/n_dim/src/demo_run.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates

# ===== Parameter grid =====

const ALL_N_VALUES       = [10, 32, 100, 316, 1000]
const ALL_ALPHA_VALUES   = [1.0, 1.25, 1.5, 1.75, 2.0]
const ALL_G_RATIO_VALUES = [0.5, 0.8, 1.0, 1.2, 2.0]
const N_SEEDS            = 5

# Already completed in first demo — exclude from this sweep
const DONE_N       = Set([10, 100, 1000])
const DONE_ALPHA   = Set([1.0, 1.5, 2.0])
const DONE_G_RATIO = Set([0.8, 1.0, 1.2])

all_conditions = [
    (N, alpha, g_ratio)
    for N       in ALL_N_VALUES
    for alpha   in ALL_ALPHA_VALUES
    for g_ratio in ALL_G_RATIO_VALUES
]

conditions = filter(all_conditions) do (N, alpha, g_ratio)
    !(N in DONE_N && alpha in DONE_ALPHA && g_ratio in DONE_G_RATIO)
end

const PROGRESS_FILE = joinpath(@__DIR__, "..", "sweep_progress.md")

# ===== Progress writer (call only inside progress_lock) =====

function write_progress(
    conditions,
    completed::Vector{Tuple{Int, Float64, Float64, String, Float64}},
    failed_list::Vector{Tuple{Int, Float64, Float64, String}},
    sweep_start::DateTime
)
    n_total     = length(conditions)
    n_done      = length(completed)
    elapsed_sec = Dates.value(Dates.now() - sweep_start) / 1000

    if n_done > 0
        avg_sec   = elapsed_sec / n_done
        remaining = (n_total - n_done) * avg_sec
        h = floor(Int, remaining / 3600)
        m = floor(Int, mod(remaining, 3600) / 60)
        eta_str = "$(h)h $(m)m"
    else
        eta_str = "—"
    end

    elapsed_min = round(elapsed_sec / 60; digits=1)

    lines = String[
        "# n\\_dim sweep progress",
        "",
        "_Updated: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))_",
        "",
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        "| Conditions | $n_done / $n_total |",
        "| Failed | $(length(failed_list)) |",
        "| Elapsed | $(elapsed_min) min |",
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

# ===== Main sweep =====

n_total       = length(conditions)
progress_lock = ReentrantLock()
completed     = Tuple{Int, Float64, Float64, String, Float64}[]
failed_list   = Tuple{Int, Float64, Float64, String}[]
sweep_start   = Dates.now()

println("Expanded sweep: $n_total conditions × $N_SEEDS seeds each")
println("Threads available: $(Threads.nthreads())")
println("Progress file: $PROGRESS_FILE")
println("="^60)

# Write initial empty progress file
lock(progress_lock) do
    write_progress(conditions, completed, failed_list, sweep_start)
end

@sync for (N, alpha, g_ratio) in conditions
    Threads.@spawn begin
        t0 = Dates.now()
        try
            run_n_dim_sweep(N, alpha, g_ratio; n_seeds=N_SEEDS, verbose=false)
            elapsed = Dates.value(Dates.now() - t0) / 1000
            lock(progress_lock) do
                push!(completed, (N, alpha, g_ratio, "✓", elapsed))
                write_progress(conditions, completed, failed_list, sweep_start)
            end
        catch e
            elapsed = Dates.value(Dates.now() - t0) / 1000
            err_str = string(e)[1:min(80, length(string(e)))]
            @warn "Condition ($N, $alpha, $g_ratio) failed" exception=e
            lock(progress_lock) do
                push!(failed_list, (N, alpha, g_ratio, err_str))
                push!(completed, (N, alpha, g_ratio, "✗", elapsed))
                write_progress(conditions, completed, failed_list, sweep_start)
            end
        end
    end
end

# ===== Final summary =====

n_failed = length(failed_list)
println("\n" * "="^60)
if n_failed == 0
    println("All $n_total conditions completed successfully.")
else
    println("$(n_total - n_failed)/$n_total conditions succeeded.")
    println("Failed:")
    for (N, alpha, g_ratio, _) in failed_list
        println("  N=$N  alpha=$alpha  g_ratio=$g_ratio")
    end
end

lock(progress_lock) do
    write_progress(conditions, completed, failed_list, sweep_start)
end
println("Progress saved to: $PROGRESS_FILE")
