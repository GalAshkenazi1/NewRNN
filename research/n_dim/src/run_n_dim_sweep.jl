"""
    run_n_dim_sweep

Main orchestration script for n_dim dimensionality research.

Supports two interfaces:
1. Function call: `run_n_dim_sweep(N, alpha, g_ratio; kwargs...)`
2. CLI: `julia run_n_dim_sweep.jl --N 100 --alpha 1.5 --g-ratio 1.0 [options]`

Both interfaces call the same core function and produce identical results.
"""

using HeavyRNN
using Random
using JSON
using Statistics
using Dates
using Printf
using ArgParse
using NPZ
using CUDA

include("utils.jl")
using .Utils

# ===== Per-Seed Worker =====

"""
    run_single_seed(N, alpha, g_ratio, seed, seed_idx, run_folder, use_gpu, save_trajectory)::Dict

Run a single seed realization: build the RNN, simulate, compute the Lyapunov
spectrum and all 6 metrics, write `intermediate/seed_<seed_idx>/*` files, and
return the per-seed result dict (same keys as a `results_by_seed` row).

Seeds both `Random` (CPU RNG) and, when `use_gpu=true`, CUDA's CURAND RNG via
`CUDA.seed!` — CURAND has its own state independent of `Base`'s RNG, so each
concurrently-spawned seed task must seed it independently to avoid correlated
or interfering random streams.
"""
function run_single_seed(
    N::Int,
    alpha::Float64,
    g_ratio::Float64,
    seed::UInt32,
    seed_idx::Int,
    run_folder::String,
    use_gpu::Bool,
    save_trajectory::Bool
)::Dict
    Random.seed!(seed)
    if use_gpu
        CUDA.seed!(seed)
    end

    T_simulation = 10000
    warmup_T = 1000
    T_record = T_simulation - warmup_T

    # --- Compute g_critical and construct RNN ---
    g_critical = predict_critical_gain(N, alpha)
    g_actual   = g_critical * g_ratio

    sampler = make_symmetric_stable_sampler(alpha)
    dynamics = make_discrete_post_activation(tanh)
    rnn = RNN(N, g_actual, sampler, dynamics)
    if use_gpu
        rnn = to_gpu(rnn)
    end

    # --- Run simulation with recording ---
    randn!(rnn.state)   # device-agnostic: works for both CPU and CuArray
    trajectory, rec = create_full_trajectory_recorder(rnn.state, T_record)
    run_simulation!(rnn, T_simulation, Quenched(); warmup_T=warmup_T, recorder=rec)

    # --- Compute Lyapunov spectrum (fresh random initial state) ---
    randn!(rnn.state)
    spectrum = extract_lyapunov_spectrum(rnn, T_simulation, warmup_T, Quenched())

    # --- Compute all 6 metrics ---
    # Metric functions require CPU arrays; transfer trajectory if it's on GPU
    trajectory_cpu = use_gpu ? Array(trajectory) : trajectory
    d_ky = compute_lyapunov_dimension(spectrum)
    slow_count = compute_slow_mode_count(spectrum; epsilon=0.01)
    pr, pr_n = compute_participation_ratio(trajectory_cpu; normalize=true)
    svca_dim = compute_svca_reliable_dimensionality(trajectory_cpu)
    d_2nn = compute_two_nn_dimension(trajectory_cpu)

    # --- Save intermediate results ---
    intermediate_dir = joinpath(run_folder, "intermediate", "seed_$seed_idx")
    ensure_dir(intermediate_dir)

    # Save spectrum as NPZ (lyapunov_exponent_index, value)
    npzwrite(
        joinpath(intermediate_dir, "spectrum.npz"),
        Dict("lyapunov_exponent_index" => collect(0:length(spectrum)-1), "value" => spectrum)
    )

    # Optionally save full trajectory as NPZ (N×T float64)
    if save_trajectory
        npzwrite(joinpath(intermediate_dir, "trajectory.npz"), Dict("trajectory" => trajectory_cpu))
    end

    # Save weights as NPZ (N×N float64) — always
    npzwrite(joinpath(intermediate_dir, "weights.npz"), Dict("W" => Array(rnn.W)))

    # Save per-seed scalar results
    seed_results = Dict(
        "seed_index" => seed_idx,
        "seed_value" => Int(seed),
        "g_critical"  => g_critical,
        "d_ky"        => d_ky,
        "slow_count"  => slow_count,
        "pr"          => pr,
        "pr_n"        => pr_n,
        "svca"        => svca_dim,
        "d_2nn"       => d_2nn
    )
    save_json(joinpath(intermediate_dir, "seed_results.json"), seed_results)

    # Save trajectory statistics (mean, var, norm arrays)
    trajectory_mean = vec(mean(trajectory_cpu; dims=2))
    trajectory_var  = vec(var(trajectory_cpu; dims=2))
    trajectory_norm_over_time = vec(sqrt.(sum(trajectory_cpu .^ 2; dims=1)))

    trajectory_stats = Dict(
        "seed_index" => seed_idx,
        "seed_value" => Int(seed),
        "N" => N,
        "T" => size(trajectory, 2),
        "warmup_T" => warmup_T,
        "trajectory_mean" => trajectory_mean,
        "trajectory_var"  => trajectory_var,
        "trajectory_norm_over_time" => trajectory_norm_over_time
    )
    save_json(joinpath(intermediate_dir, "trajectory_stats.json"), trajectory_stats)

    # --- Return per-seed result ---
    return Dict(
        "seed_index" => seed_idx,
        "seed_value" => Int(seed),
        "g_critical" => g_critical,
        "d_ky" => d_ky,
        "slow_count" => slow_count,
        "pr" => pr,
        "pr_n" => pr_n,
        "svca" => svca_dim,
        "d_2nn" => d_2nn
    )
end

# ===== Core Orchestration Function =====

"""
    run_n_dim_sweep(N::Int, alpha::Float64, g_ratio::Float64;
                    n_seeds::Int=20, output_dir::String="results",
                    save_trajectory::Bool=false, verbose::Bool=true)::Nothing

Run a complete dimensionality research sweep for given (N, alpha, g_ratio).

Generates `n_seeds` independent realizations with different random weights.
For each seed, computes all 6 dimensionality metrics and saves results.

# Arguments
- `N::Int`: Network size (number of neurons).
- `alpha::Float64`: Stability index of symmetric α-stable weight distribution (0 < α ≤ 2).
- `g_ratio::Float64`: Gain ratio g/g_critical (where g_critical is edge of chaos).
- `n_seeds::Int`: Number of independent weight realizations (default: 20).
- `output_dir::String`: Parent directory for results (default: "results").
- `save_trajectory::Bool`: Whether to save full N×T trajectories to disk (default: false).
  Set to true for detailed analysis, false for disk space efficiency.
- `verbose::Bool`: Print progress messages (default: true).

# Output Structure (from conventions.md)
Creates folder: `results/run_N_alphapX_g_ratiopY_YYYYMMDDTHHMMSS/`

Subfolders and files:
- `intermediate/seed_0/spectrum.csv` - Lyapunov spectrum (k×1)
- `intermediate/seed_0/trajectory_stats.json` - Network activity statistics
- `intermediate/seed_0/trajectory.csv` - Full trajectory (N×T) [only if save_trajectory=true]
- ... (same for seed_1, ..., seed_19)
- `results_by_seed.csv` - All 20 seeds × 9 columns (index, seed, g_crit, d_ky, slow_count, pr, pr_n, svca, d_2nn)
- `results_aggregated.json` - Statistics: mean, std, min, max for each metric
- `run_config.json` - Run metadata (N, alpha, g_ratio, T_simulation, dynamics, etc.)

# Simulation Parameters (fixed)
- `T_simulation`: 10000 steps total
- `warmup_T`: 1000 steps (discarded)
- `T_record`: 9000 steps (used for analysis)

# Metrics Computed (all 6)
1. `d_ky` - Kaplan-Yorke dimension (dynamical)
2. `slow_count` - Number of slow modes near zero
3. `pr` - Participation ratio (linear, covariance-based)
4. `pr_n` - PR normalized by N
5. `svca` - SVCA reliable dimensionality (cross-validated)
6. `d_2nn` - Two-NN intrinsic dimension (nearest-neighbor geometric)

# Notes
- Uses Quenched (fixed) weight matrices - no resampling during simulation.
- Discrete post-activation dynamics: x_{t+1} = tanh(W·x_t).
- Seed management: All seeds pre-generated before any Random.seed!() call
  to avoid deterministic correlation chains.

# Examples
```julia
# Interactive usage (from Julia REPL)
run_n_dim_sweep(100, 1.5, 1.0; n_seeds=20, output_dir="my_results")

# From another Julia script
include("path/to/run_n_dim_sweep.jl")
run_n_dim_sweep(50, 1.8, 0.95; verbose=true)
```
"""
function run_n_dim_sweep(
    N::Int,
    alpha::Float64,
    g_ratio::Float64;
    n_seeds::Int=20,
    output_dir::String=joinpath(@__DIR__, "..", "results"),
    save_trajectory::Bool=false,
    verbose::Bool=true,
    use_gpu::Bool=false
)::String

    # Validate inputs
    if N < 2
        error("N must be >= 2, got $N")
    end
    if !(0 < alpha <= 2)
        error("alpha must be in (0, 2], got $alpha")
    end
    if g_ratio <= 0
        error("g_ratio must be > 0, got $g_ratio")
    end
    if n_seeds < 1
        error("n_seeds must be >= 1, got $n_seeds")
    end

    # ===== 1. Setup: Paths, RNG, Parameters =====
    run_folder = create_run_folder(N, alpha, g_ratio, output_dir)
    if verbose
        println("Run folder: $run_folder")
    end

    # Pre-generate all seeds BEFORE any Random.seed!() call
    # This avoids deterministic correlation where seed_{n+1} depends on seed_n's RNG state
    seeds = rand(UInt32, n_seeds)

    # RNN simulation parameters (fixed across all runs)
    T_simulation = 10000
    warmup_T = 1000

    # ===== 2. Initialize Result Storage =====
    results_by_seed = Dict[]
    g_criticals = Float64[]
    start_time = Dates.now()

    # ===== 3. Main Seed Loop =====
    if verbose
        println("Starting seed loop (n_seeds=$n_seeds)...")
    end

    for seed_idx in 1:n_seeds
        seed = seeds[seed_idx]
        seed_result = run_single_seed(N, alpha, g_ratio, seed, seed_idx, run_folder, use_gpu, save_trajectory)
        # run_single_seed has returned: rnn, trajectory, spectrum are now garbage.
        # GC.gc(true) runs finalizers on those dead CuArrays so CUDA.reclaim() can
        # actually return the VRAM to the driver pool before the next seed allocates.
        # Calling GC inside run_single_seed was wrong — locals are still live there.
        if use_gpu
            GC.gc(true)
            CUDA.reclaim()
        end
        push!(g_criticals, seed_result["g_critical"])
        push!(results_by_seed, seed_result)

        if verbose
            d_ky, slow_count, pr, svca_dim, d_2nn = seed_result["d_ky"], seed_result["slow_count"], seed_result["pr"], seed_result["svca"], seed_result["d_2nn"]
            println("Seed $seed_idx/$n_seeds: d_ky=$(@sprintf "%.3f" d_ky), slow=$slow_count, pr=$(@sprintf "%.1f" pr), svca=$(@sprintf "%.1f" svca_dim), d_2nn=$(@sprintf "%.1f" d_2nn)")
        end
    end

    # ===== 5. Save per-seed results to CSV =====
    if verbose
        println("Saving results_by_seed.csv...")
    end

    csv_data = hcat(
        [r["seed_index"] for r in results_by_seed],
        [r["seed_value"] for r in results_by_seed],
        [r["g_critical"] for r in results_by_seed],
        [r["d_ky"] for r in results_by_seed],
        [r["slow_count"] for r in results_by_seed],
        [r["pr"] for r in results_by_seed],
        [r["pr_n"] for r in results_by_seed],
        [r["svca"] for r in results_by_seed],
        [r["d_2nn"] for r in results_by_seed]
    )

    headers = ["seed_index", "seed_value", "g_critical", "d_ky", "slow_count", "pr", "pr_n", "svca", "d_2nn"]
    save_csv(
        joinpath(run_folder, "results_by_seed.csv"),
        csv_data,
        headers
    )

    # ===== 6. Compute and save aggregated statistics =====
    if verbose
        println("Computing aggregated statistics...")
    end

    aggregated = compute_aggregated_stats(results_by_seed)
    save_json(
        joinpath(run_folder, "results_aggregated.json"),
        aggregated
    )

    # ===== 7. Save run configuration (metadata) =====
    # Per conventions.md §3.1 - nested structure with params, simulation_params, per_seed_status
    if verbose
        println("Saving run_config.json...")
    end

    # Compute elapsed time
    elapsed = Dates.now() - start_time
    elapsed_sec = Int(round(Dates.value(elapsed) / 1000))

    # Build per-seed status array (all successful in this implementation)
    per_seed_status = [Dict("success" => true, "error" => nothing) for _ in 1:n_seeds]

    run_config = Dict(
        "run_timestamp" => Dates.format(start_time, "yyyy-mm-ddTHH:MM:SSZ"),
        "params" => Dict(
            "N" => N,
            "alpha" => alpha,
            "g_ratio" => g_ratio
        ),
        "simulation_params" => Dict(
            "T" => T_simulation,
            "warmup_T" => warmup_T,
            "dynamics_model" => "discrete_post_activation",
            "activation_function" => "tanh",
            "weight_distribution" => "symmetric_alpha_stable"
        ),
        "seed_values" => [Int(s) for s in seeds],
        "g_critical_per_seed" => g_criticals,
        "per_seed_status" => per_seed_status,
        "overall_success" => true,
        "runtime_seconds" => elapsed_sec,
        "total_seeds" => n_seeds,
        "successful_seeds" => n_seeds,
        "save_trajectory" => save_trajectory
    )
    save_json(
        joinpath(run_folder, "run_config.json"),
        run_config
    )

    # ===== Final Summary =====
    if verbose
        elapsed_min = elapsed_sec / 60
        println("\n" * "="^60)
        println("Run complete!")
        println("  Results saved to: $run_folder")
        println("  Elapsed time: $(elapsed_min) min ($(elapsed_sec) sec)")
        println("  Per-seed CSV: results_by_seed.csv")
        println("  Aggregated stats: results_aggregated.json")
        println("  Config: run_config.json")
        println("="^60)
    end

    return run_folder
end

# ===== CLI Interface (Bottom of File) =====

# Check if this script is being run as the main script (not imported)
if abspath(PROGRAM_FILE) == @__FILE__

    function parse_cli_args()
        s = ArgParseSettings(
            prog="run_n_dim_sweep.jl",
            description="Run dimensionality research sweep for (N, alpha, g_ratio)"
        )

        @add_arg_table! s begin
            "--N"
                help = "Network size (number of neurons)"
                arg_type = Int
                required = true
            "--alpha"
                help = "Stability index of symmetric α-stable distribution (0 < α ≤ 2)"
                arg_type = Float64
                required = true
            "--g-ratio"
                help = "Gain ratio g/g_critical (where g_critical is edge of chaos)"
                arg_type = Float64
                required = true
            "--n-seeds"
                help = "Number of independent weight realizations (default: 20)"
                arg_type = Int
                default = 20
            "--output-dir"
                help = "Parent directory for results (default: ../results relative to this script)"
                arg_type = String
                default = joinpath(@__DIR__, "..", "results")
            "--save-trajectory"
                help = "Save full N×T trajectories to disk (slows run, increases disk usage)"
                action = :store_true
                default = false
            "--quiet"
                help = "Suppress progress messages"
                action = :store_true
                default = false
        end

        return parse_args(s)
    end

    # Parse command-line arguments
    args = parse_cli_args()

    # Call the core function with parsed arguments
    run_n_dim_sweep(
        args["N"],
        args["alpha"],
        args["g-ratio"];
        n_seeds=args["n-seeds"],
        output_dir=args["output-dir"],
        save_trajectory=args["save-trajectory"],
        verbose=!args["quiet"]
    )

end
