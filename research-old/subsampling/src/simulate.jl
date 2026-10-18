"""
simulate.jl — Run one RNN simulation and save full N-neuron trajectory data.

Phase 1 of the subsampling pipeline: build the network, record, measure, save.
The saved NPZ + meta JSON are the reusable inputs for subsample.jl.

Usage (from repo root):
    julia --project=. research/subsampling/src/simulate.jl \\
        --N 2000 --alpha 1.5 --g-ratio 1.0 --seed 42

Outputs written to data/trajectories/:
    N2000_alpha1.50_gratio1.00_seed42.npz        (trajectory, svca_spectrum)
    N2000_alpha1.50_gratio1.00_seed42_meta.json  (params, g_critical, full-N metrics)
"""

using HeavyRNN
using NPZ
using JSON
using ArgParse
using Random
using Statistics
using Printf

include(joinpath(@__DIR__, "utils.jl"))
using .SubsamplingUtils

# =============================================================================
# Core function
# =============================================================================

"""
    simulate_and_record(N, alpha, g_ratio, seed; kwargs...) -> Union{String, Nothing}

Build one RNN, record the full N-neuron trajectory, compute metrics, and save results.

Returns the path to the saved NPZ file, or `nothing` if skipped (already exists).

# Keyword arguments
- `output_dir`: where to save files (default: data/trajectories/ next to src/)
- `T`:          total simulation steps (default: 10000)
- `warmup_T`:   steps discarded before recording (default: 1000)
- `force`:      overwrite existing files (default: false)
- `verbose`:    print progress (default: true)
"""
function simulate_and_record(
    N       :: Int,
    alpha   :: Float64,
    g_ratio :: Float64,
    seed    :: Int;
    output_dir :: String = joinpath(@__DIR__, "..", "data", "trajectories"),
    T          :: Int    = 10_000,
    warmup_T   :: Int    = 1_000,
    force      :: Bool   = false,
    verbose    :: Bool   = true,
)::Union{String, Nothing}

    basename  = run_basename(N, alpha, g_ratio, seed)
    npz_path  = joinpath(output_dir, basename * ".npz")
    meta_path = joinpath(output_dir, basename * "_meta.json")

    if isfile(npz_path) && !force
        verbose && println("Skipping (exists): $npz_path")
        return nothing
    end

    ensure_dir(output_dir)

    T_record = T - warmup_T

    Random.seed!(seed)
    g_critical = predict_critical_gain(N, alpha)
    g_actual   = g_critical * g_ratio
    sampler    = make_symmetric_stable_sampler(alpha)
    dynamics   = make_discrete_post_activation(tanh)
    rnn        = RNN(N, g_actual, sampler, dynamics)

    # -------------------------------------------------------------------------
    # Trajectory recording
    # -------------------------------------------------------------------------
    randn!(rnn.state)
    traj, rec_full = create_full_trajectory_recorder(rnn.state, T_record)
    run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec_full)

    pr, pr_n      = compute_participation_ratio(traj; normalize=true)
    R_svca        = compute_svca_spectrum(traj)
    explained_var = svca_explained_var(R_svca)
    fit           = svca_log_log_fit(R_svca)

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------
    npzwrite(npz_path, Dict(
        "trajectory"    => Float32.(traj),           # N×T_record, halved disk vs Float64
        "svca_spectrum" => Float32.(R_svca),         # full R_true vector for later plotting
    ))

    meta = Dict(
        "N"          => N,
        "alpha"      => alpha,
        "g_ratio"    => g_ratio,
        "seed"       => seed,
        "T"          => T,
        "warmup_T"   => warmup_T,
        "T_record"   => T_record,
        "g_critical" => g_critical,
        "full_metrics" => Dict(
            "pr"               => pr,
            "pr_n"             => pr_n,
            "explained_var"    => explained_var,
            "log_log_slope"    => fit.slope,
            "log_log_r2"       => fit.r2,
            "log_log_n_points" => fit.n_points,
        ),
    )
    save_json(meta_path, meta)

    if verbose
        println("Saved: $npz_path")
        println(@sprintf("  full-N metrics: pr=%.1f  expl_var=%d  log_log_slope=%.3f  r2=%.3f",
                         pr, explained_var, fit.slope, fit.r2))
    end

    return npz_path
end

# =============================================================================
# CLI
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__

    function _parse_cli()
        s = ArgParseSettings(
            prog        = "simulate.jl",
            description = "Run one RNN simulation and record full N-neuron trajectory data."
        )
        @add_arg_table! s begin
            "--N"
                arg_type = Int
                required = true
                help = "Network size"
            "--alpha"
                arg_type = Float64
                required = true
                help = "Stability index (0 < α ≤ 2)"
            "--g-ratio"
                arg_type = Float64
                required = true
                help = "Gain ratio  g / g_critical"
            "--seed"
                arg_type = Int
                required = true
                help = "Random seed"
            "--T"
                arg_type = Int
                default  = 10_000
                help = "Total simulation steps (default: 10000)"
            "--warmup-T"
                arg_type = Int
                default  = 1_000
                help = "Warmup steps, not recorded (default: 1000)"
            "--output-dir"
                arg_type = String
                default  = joinpath(@__DIR__, "..", "data", "trajectories")
                help = "Directory for output files"
            "--force"
                action  = :store_true
                help = "Overwrite existing files"
            "--quiet"
                action  = :store_true
                help = "Suppress progress output"
        end
        return parse_args(s)
    end

    args = _parse_cli()

    simulate_and_record(
        args["N"],
        args["alpha"],
        args["g-ratio"],
        args["seed"];
        output_dir = args["output-dir"],
        T          = args["T"],
        warmup_T   = args["warmup-T"],
        force      = args["force"],
        verbose    = !args["quiet"],
    )

end
