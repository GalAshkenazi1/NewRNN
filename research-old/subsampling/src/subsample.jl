"""
subsample.jl — Compute subsampled dimensionality metrics from saved trajectory files.

Phase 2 of the subsampling pipeline: load a saved N-neuron trajectory, draw many
random M-neuron subsets, compute all metrics on each, and save the results.

Operates independently of simulate.jl — any trajectory NPZ + meta JSON pair
can be processed here with arbitrary M values and n_groups.

Usage (single file):
    julia --project=. research/subsampling/src/subsample.jl \\
        --input data/trajectories/N2000_alpha1.50_gratio1.00_seed1.npz

Usage (whole directory):
    julia --project=. research/subsampling/src/subsample.jl \\
        --input-dir data/trajectories/

Output written to data/subsampling/:
    N2000_alpha1.50_gratio1.00_seed1_subsampling.json
"""

using HeavyRNN
using NPZ
using ArgParse
using Random

include(joinpath(@__DIR__, "utils.jl"))
using .SubsamplingUtils

# =============================================================================
# Default grid
# =============================================================================

const DEFAULT_M_VALUES = [50, 100, 200, 315, 500, 630, 794, 1000, 1258, 1587, 2000]

# =============================================================================
# Core subsampling functions
# =============================================================================

"""
    subsample_once(traj_full, M) -> Dict{String, Any}

Draw one random M-neuron subset and compute PR and SVCA spectrum metrics.

Metrics returned: pr, pr_n, explained_var, log_log_slope, log_log_r2, log_log_n_points.
"""
function subsample_once(traj_full::Matrix{Float64}, M::Int)
    N   = size(traj_full, 1)
    idx = randperm(N)[1:M]
    sub = traj_full[idx, :]

    pr, pr_n      = compute_participation_ratio(sub; normalize=true)
    R_svca        = compute_svca_spectrum(sub)
    explained_var = svca_explained_var(R_svca)
    fit           = svca_log_log_fit(R_svca)

    return Dict{String, Any}(
        "pr"               => pr,
        "pr_n"             => pr_n,
        "explained_var"    => explained_var,
        "log_log_slope"    => fit.slope,
        "log_log_r2"       => fit.r2,
        "log_log_n_points" => fit.n_points,
    )
end

"""
    subsample_one_size(traj_full, M, n_groups) -> Vector{Dict}

Draw `n_groups` independent random M-neuron subsets.
"""
function subsample_one_size(traj_full::Matrix{Float64}, M::Int, n_groups::Int)
    return [subsample_once(traj_full, M) for _ in 1:n_groups]
end

"""
    subsample_all_sizes(traj_full, M_values, n_groups) -> Dict{Int, Vector{Dict}}

Loop over all M values and draw `n_groups` subsets for each. Skips M ≥ N.
"""
function subsample_all_sizes(traj_full::Matrix{Float64}, M_values::Vector{Int}, n_groups::Int)
    N = size(traj_full, 1)
    return Dict(
        M => subsample_one_size(traj_full, M, n_groups)
        for M in M_values if M < N
    )
end

# =============================================================================
# File-level processing
# =============================================================================

"""
    process_trajectory_file(npz_path; kwargs...) -> String

Load a saved trajectory NPZ and its companion _meta.json, compute subsampled
metrics for all M values, and write a _subsampling.json to output_dir.

Returns the path of the written JSON file.
Skips (and returns the existing path) if the output already exists and force=false.
"""
function process_trajectory_file(
    npz_path   :: String;
    M_values   :: Vector{Int} = DEFAULT_M_VALUES,
    n_groups   :: Int         = 10,
    output_dir :: String      = joinpath(@__DIR__, "..", "data", "subsampling"),
    force      :: Bool        = false,
    verbose    :: Bool        = true,
)::String
    meta_path = replace(npz_path, r"\.npz$" => "_meta.json")
    isfile(meta_path) || error("Meta file not found: $meta_path")

    meta    = load_json(meta_path)
    N       = meta["N"]
    alpha   = Float64(meta["alpha"])
    g_ratio = Float64(meta["g_ratio"])
    seed    = Int(meta["seed"])

    out_path = joinpath(output_dir, run_basename(N, alpha, g_ratio, seed) * "_subsampling.json")

    if isfile(out_path) && !force
        verbose && println("Skipping (exists): $out_path")
        return out_path
    end

    ensure_dir(output_dir)
    verbose && println("Processing: $npz_path")

    data      = npzread(npz_path)
    traj_full = Float64.(data["trajectory"])

    results = subsample_all_sizes(traj_full, M_values, n_groups)

    # JSON keys must be strings
    serialized = Dict(string(M) => groups for (M, groups) in results)

    output = Dict(
        "N_source"    => N,
        "alpha"       => alpha,
        "g_ratio"     => g_ratio,
        "seed"        => seed,
        "M_values"    => sort(collect(keys(results))),
        "n_groups"    => n_groups,
        "subsampling" => serialized,
    )
    save_json(out_path, output)

    verbose && println("  → saved: $out_path")
    return out_path
end

# =============================================================================
# CLI
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__

    function _parse_cli()
        s = ArgParseSettings(
            prog        = "subsample.jl",
            description = "Compute subsampled metrics from saved trajectory NPZ files."
        )
        @add_arg_table! s begin
            "--input"
                arg_type = String
                default  = nothing
                help = "Path to a single .npz trajectory file"
            "--input-dir"
                arg_type = String
                default  = nothing
                help = "Directory of .npz files — processes all (skips _meta files)"
            "--M-values"
                arg_type = String
                default  = join(DEFAULT_M_VALUES, ",")
                help = "Comma-separated M values (default: $(join(DEFAULT_M_VALUES, ',')))"
            "--n-groups"
                arg_type = Int
                default  = 10
                help = "Random subsets per M value (default: 10)"
            "--output-dir"
                arg_type = String
                default  = joinpath(@__DIR__, "..", "data", "subsampling")
                help = "Output directory for subsampling JSON files"
            "--force"
                action = :store_true
                help = "Overwrite existing output files"
            "--quiet"
                action = :store_true
                help = "Suppress progress output"
        end
        return parse_args(s)
    end

    args     = _parse_cli()
    M_values = parse.(Int, split(args["M-values"], ","))
    verbose  = !args["quiet"]
    kwargs   = (
        M_values   = M_values,
        n_groups   = args["n-groups"],
        output_dir = args["output-dir"],
        force      = args["force"],
        verbose    = verbose,
    )

    if args["input"] !== nothing
        process_trajectory_file(args["input"]; kwargs...)

    elseif args["input-dir"] !== nothing
        dir   = args["input-dir"]
        files = filter(
            f -> endswith(f, ".npz") && !occursin("_meta", f),
            readdir(dir, join=true)
        )
        isempty(files) && (println("No .npz files found in $dir"); exit(1))
        for f in sort(files)
            process_trajectory_file(f; kwargs...)
        end

    else
        println("Error: provide --input <file> or --input-dir <dir>")
        exit(1)
    end

end
