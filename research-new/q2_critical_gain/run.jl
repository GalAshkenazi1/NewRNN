#!/usr/bin/env julia
# run.jl — CLI for the Q2 study (MLE-based vs eigenvalue-based critical gain).
#
#   # measure one cell at the real N and project the full sweep (do this first)
#   julia --project=. -t 18 research-new/q2_critical_gain/run.jl --calibrate
#
#   # small end-to-end check
#   julia --project=. -t 4 research-new/q2_critical_gain/run.jl --sweep \
#       --N 200 --alphas 1.5,2.0 --n-realizations 2 --g-factors 0.6,0.9,1.0,1.1,1.4,2.0 --acc-T 300
#
#   # the real run, then figures
#   julia --project=. -t 18 research-new/q2_critical_gain/run.jl --sweep
#   julia --project=. research-new/q2_critical_gain/run.jl --plot research-new/q2_critical_gain/results/q2_<ts>
#
#   # resume an interrupted sweep (skips finished gains)
#   julia --project=. -t 18 research-new/q2_critical_gain/run.jl --sweep --resume research-new/q2_critical_gain/results/q2_<ts>
#
# Output lands in research-new/q2_critical_gain/results/q2_<timestamp>/ (gitignored).

using ArgParse

include(joinpath(@__DIR__, "q2.jl"))
include(joinpath(@__DIR__, "plots.jl"))

function parse_cli(argv = ARGS)
    s = ArgParseSettings(prog = "run.jl",
        description = "Q2: compare the MLE-based and eigenvalue-based critical gain.")
    @add_arg_table! s begin
        "--calibrate"; action = :store_true; help = "time one cell at the real N and project the sweep"
        "--sweep";     action = :store_true; help = "run the sweep"
        "--plot";      arg_type = String; default = nothing; help = "make figures for an existing sweep directory"
        "--resume";    arg_type = String; default = nothing; help = "resume a sweep directory"
        # config overrides
        "--alphas";          arg_type = String;  default = nothing; help = "comma-separated alphas"
        "--N";               arg_type = Int;     default = nothing
        "--n-realizations";  arg_type = Int;     default = nothing
        "--n-pilot";         arg_type = Int;     default = nothing
        "--g-factors";       arg_type = String;  default = nothing; help = "comma-separated multiples of the per-alpha anchor"
        "--warmup-T";        arg_type = Int;     default = nothing
        "--align-T";         arg_type = Int;     default = nothing
        "--acc-T";           arg_type = Int;     default = nothing
        "--state-init-scale"; arg_type = Float64; default = nothing
        "--lyap-k";          arg_type = Int;     default = nothing; help = "0 = full spectrum (k = N)"
        "--master-seed";     arg_type = Int;     default = nothing
        "--output-root";     arg_type = String;  default = nothing
        "--no-spectra";      action = :store_true; help = "do not save full spectra (not recommended)"
    end
    return parse_args(argv, s)
end

const FLAG_TO_FIELD = Dict(
    "N" => :N, "n-realizations" => :n_realizations, "n-pilot" => :n_pilot,
    "warmup-T" => :warmup_T, "align-T" => :align_T, "acc-T" => :acc_T,
    "state-init-scale" => :state_init_scale, "lyap-k" => :lyap_k,
    "master-seed" => :master_seed, "output-root" => :output_root,
)

function config_from_args(a::Dict)
    kw = Dict{Symbol,Any}()
    for (flag, field) in FLAG_TO_FIELD
        v = get(a, flag, nothing); v === nothing || (kw[field] = v)
    end
    a["alphas"]    === nothing || (kw[:alphas]    = parse.(Float64, strip.(split(a["alphas"], ","))))
    a["g-factors"] === nothing || (kw[:g_factors] = parse.(Float64, strip.(split(a["g-factors"], ","))))
    a["no-spectra"] && (kw[:save_spectra] = false)
    return Q2Config(; kw...)
end

function main(argv = ARGS)
    a = parse_cli(argv)

    if a["plot"] !== nothing
        files = make_all_plots(a["plot"])
        println("Wrote $(length(files)) figures:")
        foreach(f -> println("  ", f), files)
        return 0
    end

    cfg = config_from_args(a)
    validate(cfg)
    println("alphas: $(cfg.alphas)")
    println("N=$(cfg.N)  k=$(lyap_k(cfg))  realizations=$(cfg.n_realizations)  gains=$(length(cfg.g_factors))")
    println("T: warmup=$(cfg.warmup_T) + align=$(cfg.align_T) + acc=$(cfg.acc_T) = $(total_T(cfg))")
    println("threads: $(Threads.nthreads())   cells: $(length(cfg.alphas)*cfg.n_realizations*length(cfg.g_factors))")

    if a["calibrate"]
        calibrate(cfg)
        return 0
    end
    if a["sweep"]
        out = run_sweep(cfg; resume_dir = a["resume"])
        println("\nDone. Results: $(out.outdir)")
        println("counts rows: $(size(out.counts,1))   transitions rows: $(size(out.transitions,1))")
        if !isempty(out.transitions)
            println("\n--- transition gap by alpha ---")
            show(build_delta(out.transitions); allrows = true, allcols = true)
            println()
        end
        return 0
    end

    println("\nNothing to do: pass --calibrate, --sweep or --plot DIR (see --help).")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
