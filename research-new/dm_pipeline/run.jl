#!/usr/bin/env julia
# run.jl — command-line entry point for one D(M) condition.
#
#   julia --project=. research-new/dm_pipeline/run.jl \
#       --alpha 1.75 --g-ratio 1.0 --N 2000 \
#       --n-realizations 20 --n-subsamples 10 \
#       --metrics pr_cov,svca_slope,svca_n90 --g-star-method eigen
#
# Every flag is optional; anything omitted falls back to the defaults in constants.jl.
# Use --dry-run to print the resolved configuration and the planned M grid without computing.

using ArgParse

include(joinpath(@__DIR__, "DMPipeline.jl"))
using .DMPipeline

function parse_cli(argv = ARGS)
    s = ArgParseSettings(
        prog = "run.jl",
        description = "Run one D(M) condition (alpha, g_ratio) over many network realizations.")

    @add_arg_table! s begin
        # --- model ---
        "--N";                arg_type = Int;     default = nothing; help = "network size"
        "--alpha";            arg_type = Float64; default = nothing; help = "Levy stability index alpha (2 = Gaussian)"
        "--g-ratio";          arg_type = Float64; default = nothing; help = "g / g*, the condition axis"
        # --- g* ---
        "--g-star-method";    arg_type = String;  default = nothing; help = "eigen | mle"
        # --- simulation ---
        "--T-total";          arg_type = Int;     default = nothing; help = "TOTAL steps (warmup included)"
        "--warmup-T";         arg_type = Int;     default = nothing; help = "burn-in steps, discarded"
        "--state-init-scale"; arg_type = Float64; default = nothing; help = "sigma of the initial state"
        "--input-std";        arg_type = Float64; default = nothing; help = "std of the Gaussian input (0 = autonomous)"
        "--record-stride";    arg_type = Int;     default = nothing; help = "record every k-th step"
        # --- realizations & subsampling ---
        "--n-realizations";   arg_type = Int;     default = nothing; help = "networks per condition"
        "--n-subsamples";     arg_type = Int;     default = nothing; help = "subsample repeats per M"
        "--M-grid-mode";      arg_type = String;  default = nothing; help = "log | linear | explicit"
        "--M-min";            arg_type = Int;     default = nothing; help = "smallest M"
        "--M-n-points";       arg_type = Int;     default = nothing; help = "number of M values"
        "--M-grid-explicit";  arg_type = String;  default = nothing; help = "comma-separated M list (with --M-grid-mode explicit)"
        "--no-full-N";        action   = :store_true;                help = "exclude M = N from the grid"
        # --- metrics ---
        "--metrics";          arg_type = String;  default = nothing; help = "comma-separated: pr_cov,svca_slope,svca_n90"
        "--pr-var-tol";       arg_type = Float64; default = nothing; help = "collapse threshold on mean per-neuron variance"
        "--svca-k-min";       arg_type = Int;     default = nothing; help = "first SVC index in the log-log fit"
        "--svca-k-max";       arg_type = Int;     default = nothing; help = "last SVC index (must be <= M_min/2)"
        "--svca-block-len";   arg_type = Int;     default = nothing; help = "interleaved train/test block length"
        "--svca-n-split-rounds"; arg_type = Int;  default = nothing; help = "neuron splits averaged per spectrum"
        # --- reproducibility / output ---
        "--master-seed";      arg_type = Int;     default = nothing; help = "seed all realization seeds derive from"
        "--output-root";      arg_type = String;  default = nothing; help = "directory that run folders are created in"
        "--save-trajectories";      action = :store_true; help = "persist full trajectories (large)"
        "--save-subsample-level";   action = :store_true; help = "persist every individual subsample draw"
        "--save-subsample-indices"; action = :store_true; help = "persist the neuron indices drawn"
        "--dry-run";                action = :store_true; help = "print the resolved config and M grid, then exit"
    end
    return parse_args(argv, s)
end

# CLI flag -> DMConfig field, for the plain value-carrying options.
const FLAG_TO_FIELD = Dict(
    "N" => :N, "alpha" => :alpha, "g-ratio" => :g_ratio,
    "T-total" => :T_total, "warmup-T" => :warmup_T,
    "state-init-scale" => :state_init_scale, "input-std" => :input_std,
    "record-stride" => :record_stride,
    "n-realizations" => :n_realizations, "n-subsamples" => :n_subsamples,
    "M-min" => :M_min, "M-n-points" => :M_n_points,
    "pr-var-tol" => :pr_var_tol,
    "svca-k-min" => :svca_k_min, "svca-k-max" => :svca_k_max,
    "svca-block-len" => :svca_block_len, "svca-n-split-rounds" => :svca_n_split_rounds,
    "master-seed" => :master_seed, "output-root" => :output_root,
)

"""
    config_from_args(a) -> DMConfig

Build a `DMConfig` from parsed CLI arguments: anything not supplied keeps its `constants.jl` default.
"""
function config_from_args(a::Dict)
    kw = Dict{Symbol,Any}()
    for (flag, field) in FLAG_TO_FIELD
        v = get(a, flag, nothing)
        v === nothing || (kw[field] = v)
    end

    a["g-star-method"] === nothing || (kw[:g_star_method] = Symbol(a["g-star-method"]))
    a["M-grid-mode"]   === nothing || (kw[:M_grid_mode]   = Symbol(a["M-grid-mode"]))
    a["metrics"]       === nothing || (kw[:metrics] = Symbol.(strip.(split(a["metrics"], ","))))
    a["M-grid-explicit"] === nothing ||
        (kw[:M_grid_explicit] = parse.(Int, strip.(split(a["M-grid-explicit"], ","))))

    a["no-full-N"]               && (kw[:include_full_N]         = false)
    a["save-trajectories"]       && (kw[:save_trajectories]      = true)
    a["save-subsample-level"]    && (kw[:save_subsample_level]   = true)
    a["save-subsample-indices"]  && (kw[:save_subsample_indices] = true)

    return DMConfig(; kw...)
end

function main(argv = ARGS)
    a = parse_cli(argv)
    cfg = config_from_args(a)
    validate(cfg)

    ms = m_grid(cfg)
    metrics_str = join(String.(cfg.metrics), ", ")
    println("Condition: alpha=$(cfg.alpha)  g_ratio=$(cfg.g_ratio)  N=$(cfg.N)")
    println("Realizations: $(cfg.n_realizations)   subsamples/M: $(cfg.n_subsamples)   threads: $(Threads.nthreads())")
    println("Metrics: $metrics_str")
    println("g*: $(cfg.g_star_method)")
    println("M grid ($(length(ms))): $ms")

    if a["dry-run"]
        println("\n--dry-run: nothing computed.")
        return 0
    end

    out = run_condition(cfg)
    println("\nDone. Results: $(out.outdir)")
    nrow_summary = size(out.summary, 1)
    println("summary.csv rows: $nrow_summary   realizations.csv rows: $(size(out.realizations, 1))")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
