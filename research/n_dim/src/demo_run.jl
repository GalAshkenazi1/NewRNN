"""
Fresh sweep near g*: 225 conditions (5 Ns × 5 alphas × 9 g_ratios).

g_ratio ranges over [G_RATIO_START, G_RATIO_END] in steps of G_RATIO_STEP
(0.9 to 1.1 in steps of 0.025, including 1.0) — a tighter scan around the
critical gain than the original 5×5×5 sweep.

Uses corrected predict_critical_gain (100_000 samples, zero-allocation).
GPU-accelerated for N >= 750; CPU otherwise.

Usage (from repo root, inside tmux or with nohup):
    julia --project=. --threads 20 research/n_dim/src/demo_run.jl
"""

include(joinpath(@__DIR__, "run_n_dim_sweep.jl"))

using Dates

const N_SEEDS       = 5
const RESULTS_DIR   = joinpath(@__DIR__, "..", "results")
const PROGRESS_FILE = joinpath(@__DIR__, "..", "sweep_progress.md")

# ===== g_ratio range: 0.9 to 1.1 in steps of 0.025 (9 values) =====

const G_RATIO_START = 0.9
const G_RATIO_END   = 1.1
const G_RATIO_STEP  = 0.025
const G_RATIOS      = collect(G_RATIO_START:G_RATIO_STEP:G_RATIO_END)

# ===== Fresh 5×5×9 = 225 condition grid =====

const ALL_CONDITIONS = Tuple{Int,Float64,Float64}[
    (N, a, g)
    for N in [10, 32, 100, 316, 1000]
    for a in [1.0, 1.25, 1.5, 1.75, 2.0]
    for g in G_RATIOS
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

# ===== Guard: only execute sweep when run as a script =====

if abspath(PROGRAM_FILE) == @__FILE__

    progress_lock = ReentrantLock()
    completed     = Tuple{Int, Float64, Float64, String, Float64}[]
    failed_list   = Tuple{Int, Float64, Float64, String}[]
    sweep_start   = Dates.now()

    println("Fresh 5×5×9 sweep: $(length(ALL_CONDITIONS)) conditions × $N_SEEDS seeds each")
    println("Threads available: $(Threads.nthreads())")
    println("Progress file: $PROGRESS_FILE")
    println("="^60)

    write_progress(completed, failed_list, sweep_start)

    @sync for (N, alpha, g_ratio) in ALL_CONDITIONS
        Threads.@spawn begin
            t0 = Dates.now()
            try
                run_n_dim_sweep(N, alpha, g_ratio;
                    n_seeds=N_SEEDS,
                    verbose=false,
                    use_gpu=(N >= 750))
                elapsed = Dates.value(Dates.now() - t0) / 1000
                lock(progress_lock) do
                    push!(completed, (N, alpha, g_ratio, "✓", elapsed))
                    write_progress(completed, failed_list, sweep_start)
                end
            catch e
                elapsed = Dates.value(Dates.now() - t0) / 1000
                err_str = string(e)[1:min(80, length(string(e)))]
                @warn "Condition ($N, $alpha, $g_ratio) failed" exception=e
                lock(progress_lock) do
                    push!(failed_list, (N, alpha, g_ratio, err_str))
                    push!(completed, (N, alpha, g_ratio, "✗", elapsed))
                    write_progress(completed, failed_list, sweep_start)
                end
            end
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
