"""
    Utils module for n_dim research

Provides file I/O and utility functions for coordinating research sweeps.
"""
module Utils

using JSON
using CSV
using Statistics
using Dates
using Tables

export ensure_dir, current_datetime_compact, save_json, load_json, save_csv,
       compute_aggregated_stats, create_run_folder

# ===== Directory Management =====

"""
    ensure_dir(path::String)::Nothing

Create a directory and all parent directories if they don't exist (mkdir -p equivalent).

# Arguments
- `path::String`: Path to the directory to create.

# Returns
Nothing. Creates directories in-place.
"""
function ensure_dir(path::String)::Nothing
    if !isdir(path)
        mkpath(path)
    end
    return nothing
end

# ===== Timestamps =====

"""
    current_datetime_compact()::String

Return the current date and time as a compact ISO 8601 string: YYYYMMDDTHHMMSS

# Example
```julia
ts = current_datetime_compact()  # "20260525T143512"
```
"""
function current_datetime_compact()::String
    now_dt = now()
    return Dates.format(now_dt, "yyyymmddTHHMMSS")
end

# ===== JSON I/O =====

"""
    save_json(path::String, data::Dict)::Nothing

Save a dictionary to a JSON file with pretty-printing.

# Arguments
- `path::String`: File path (should end in .json).
- `data::Dict`: Dictionary to save.

# Returns
Nothing. Writes to disk.
"""
function save_json(path::String, data::Dict)::Nothing
    open(path, "w") do io
        JSON.print(io, data, 2)  # indent=2 for readability
    end
    return nothing
end

"""
    load_json(path::String)::Dict

Load a JSON file into a dictionary.

# Arguments
- `path::String`: File path (should be valid JSON).

# Returns
Dictionary parsed from the JSON file.
"""
function load_json(path::String)::Dict
    data = open(path, "r") do io
        JSON.parse(io)
    end
    return data
end

# ===== CSV I/O =====

"""
    save_csv(path::String, data::AbstractMatrix, headers::Vector{String})::Nothing

Save a matrix to a CSV file with headers.

# Arguments
- `path::String`: File path (should end in .csv).
- `data::AbstractMatrix`: Matrix of numeric data (rows = observations, cols = variables).
- `headers::Vector{String}`: Column names (length must match data columns).

# Returns
Nothing. Writes to disk.
"""
function save_csv(path::String, data::AbstractMatrix, headers::Vector{String})::Nothing
    if size(data, 2) != length(headers)
        error("Number of headers ($(length(headers))) must match data columns ($(size(data, 2)))")
    end

    # Convert to DataFrame and write
    df = Tables.table(data; header=Symbol.(headers))
    CSV.write(path, df)
    return nothing
end

# ===== Statistics Aggregation =====

"""
    compute_aggregated_stats(results_by_seed::Vector{Dict})::Dict

Compute mean, std, min, max statistics for each metric across all seeds.

Follows the nested structure specified in conventions.md §3.3:
```
{
  "d_ky": {"mean": ..., "std": ..., "min": ..., "max": ...},
  "slow_count": {...},
  ...
}
```

# Arguments
- `results_by_seed::Vector{Dict}`: Vector of per-seed result dictionaries.
  Each dict should have keys: "d_ky", "slow_count", "pr", "pr_n", "svca", "d_2nn" (and others).

# Returns
Dictionary with nested aggregated statistics (one dict per metric).

# Example
```julia
results = [
    Dict("d_ky" => 10.5, "pr" => 45.2, ...),
    Dict("d_ky" => 11.2, "pr" => 46.1, ...)
]
agg = compute_aggregated_stats(results)
# agg => Dict("d_ky" => Dict("mean" => 10.85, "std" => 0.35, ...), ...)
```
"""
function compute_aggregated_stats(results_by_seed::Vector{Dict})::Dict
    if isempty(results_by_seed)
        return Dict()
    end

    # Metrics to aggregate (exclude metadata fields)
    metrics_to_aggregate = ["d_ky", "slow_count", "pr", "pr_n", "svca", "d_2nn"]

    agg_stats = Dict()

    for metric in metrics_to_aggregate
        values = Float64[]
        for result in results_by_seed
            if haskey(result, metric)
                push!(values, Float64(result[metric]))
            end
        end

        if !isempty(values)
            # Create nested structure per conventions.md
            agg_stats[metric] = Dict(
                "mean" => mean(values),
                "std" => std(values; corrected=false),
                "min" => minimum(values),
                "max" => maximum(values)
            )
        end
    end

    return agg_stats
end

# ===== Run Folder Setup =====

"""
    create_run_folder(N::Int, alpha::Float64, g_ratio::Float64, output_dir::String)::String

Create a run folder and its subdirectories following conventions.md structure.

Creates a folder named `run_N_alphapX_g_ratiopY_TIMESTAMP/` with subdirectories:
- `intermediate/` (for intermediate data across all seeds)
- `intermediate/seed_0/`, `intermediate/seed_1/`, ..., `intermediate/seed_19/` (for 20 seeds)

Dots in numeric parameters are replaced with 'p' (e.g., alpha=1.5 → "1p5").

# Arguments
- `N::Int`: Network size.
- `alpha::Float64`: Stability index.
- `g_ratio::Float64`: Gain ratio (g / g_critical).
- `output_dir::String`: Parent output directory.

# Returns
String: path to the created run folder.

# Notes
- Folder is named with timestamp to ensure uniqueness.
- All subdirectories are created.
- The folder is idempotent: re-running creates a new timestamped folder.
"""
function create_run_folder(N::Int, alpha::Float64, g_ratio::Float64, output_dir::String)::String
    # Ensure parent output directory exists
    ensure_dir(output_dir)

    # Format numeric parameters: replace dots with '-'
    alpha_str = replace(string(alpha), "." => "-")
    g_ratio_str = replace(string(g_ratio), "." => "-")
    timestamp = current_datetime_compact()

    # Create run folder name
    run_folder_name = "run_$(N)_$(alpha_str)_$(g_ratio_str)_$(timestamp)"
    run_folder = joinpath(output_dir, run_folder_name)

    # Create main run folder
    ensure_dir(run_folder)

    # Create intermediate directory
    intermediate_dir = joinpath(run_folder, "intermediate")
    ensure_dir(intermediate_dir)

    # Create seed subdirectories (0-indexed for Python compatibility)
    # Default to 20 seeds (can be generalized later if needed)
    for seed_idx in 0:19
        seed_dir = joinpath(intermediate_dir, "seed_$seed_idx")
        ensure_dir(seed_dir)
    end

    return run_folder
end

end  # module Utils
