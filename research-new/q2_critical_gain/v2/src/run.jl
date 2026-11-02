#!/usr/bin/env julia
# run_v2.jl — CLI for the Q2 v2 study (two measurement modes).
#
# !! STATUS: authored while the v1 sweep occupies the machine; NOT yet run or syntax-checked.
# !! Smoke-test at small N before trusting any output (Phase 1).
#
#   # Mode B — precise transition gains, many realizations (the cheap one)
#   julia --project=. -t 18 research-new/q2_critical_gain/run_v2.jl --mode mle \
#       --n-realizations 50 --mle-acc-T 20000
#
#   # Mode A — the count curves (like v1 but ~9x cheaper)
#   julia --project=. -t 18 research-new/q2_critical_gain/run_v2.jl --mode spectrum \
#       --k-cap 600 --reorth-every 5
#
#   # equivalence check against the finished v1 run (same seeds, same alphas)
#   julia --project=. -t 18 research-new/q2_critical_gain/run_v2.jl --mode spectrum \
#       --k-cap 600 --reorth-every 5 --alphas 2.0 --n-realizations 2
#
#   # resume / dry-run
#   julia --project=. -t 18 research-new/q2_critical_gain/run_v2.jl --mode mle --resume DIR
#   julia --project=. research-new/q2_critical_gain/run_v2.jl --mode mle --dry-run
#
# Output: research-new/q2_critical_gain/results/q2v2_<mode>_<timestamp>/ (gitignored).
# The v2 schema (units.csv / eigen_curve.csv) differs from v1 on purpose, so the two datasets
# cannot be mixed by accident.

using ArgParse

include(joinpath(@__DIR__, "q2.jl"))

function parse_cli(argv = ARGS)
    s = ArgParseSettings(prog = "run_v2.jl",
        description = "Q2 v2: :spectrum (count curves) or :mle (bisected transition gains).")
    @add_arg_table! s begin
        "--mode";            arg_type = String;  default = nothing; help = "spectrum | mle"
        "--resume";          arg_type = String;  default = nothing; help = "resume a v2 run directory"
        "--dry-run";         action   = :store_true; help = "print the resolved config and grids, then exit"
        # model / sweep
        "--alphas";          arg_type = String;  default = nothing; help = "comma-separated alphas"
        "--N";               arg_type = Int;     default = nothing
        "--n-realizations";  arg_type = Int;     default = nothing
        "--n-pilot";         arg_type = Int;     default = nothing
        "--g-factors";       arg_type = String;  default = nothing; help = "comma-separated (mode spectrum)"
        "--eigen-n-points";  arg_type = Int;     default = nothing
        # Lyapunov cost knobs
        "--k-cap";           arg_type = Int;     default = nothing; help = "mode spectrum: max exponents"
        "--mle-k";           arg_type = Int;     default = nothing; help = "mode mle: small k (not 1)"
        "--reorth-every";    arg_type = Int;     default = nothing
        "--warmup-T";        arg_type = Int;     default = nothing
        "--align-T";         arg_type = Int;     default = nothing
        "--acc-T";           arg_type = Int;     default = nothing; help = "mode spectrum"
        "--mle-acc-T";       arg_type = Int;     default = nothing; help = "mode mle"
        # bisection
        "--bisect-maxiter";  arg_type = Int;     default = nothing
        "--bisect-rel-tol";  arg_type = Float64; default = nothing
        "--no-noise-stop";   action   = :store_true; help = "keep bisecting past the MLE noise floor"
        # censoring
        "--trunc-frac";      arg_type = Float64; default = nothing
        "--no-retry-truncated"; action = :store_true
        # reproducibility / output
        "--master-seed";     arg_type = Int;     default = nothing
        "--output-root";     arg_type = String;  default = nothing
        "--no-spectra";      action   = :store_true
    end
    return parse_args(argv, s)
end

const FLAG_TO_FIELD = Dict(
    "N" => :N, "n-realizations" => :n_realizations, "n-pilot" => :n_pilot,
    "eigen-n-points" => :eigen_n_points,
    "k-cap" => :k_cap, "mle-k" => :mle_k, "reorth-every" => :reorth_every,
    "warmup-T" => :warmup_T, "align-T" => :align_T,
    "acc-T" => :acc_T, "mle-acc-T" => :mle_acc_T,
    "bisect-maxiter" => :bisect_maxiter, "bisect-rel-tol" => :bisect_rel_tol,
    "trunc-frac" => :trunc_frac,
    "master-seed" => :master_seed, "output-root" => :output_root,
)

function config_from_args(a::Dict)
    kw = Dict{Symbol,Any}()
    for (flag, field) in FLAG_TO_FIELD
        v = get(a, flag, nothing); v === nothing || (kw[field] = v)
    end
    a["mode"]      === nothing || (kw[:mode]    = Symbol(a["mode"]))
    a["alphas"]    === nothing || (kw[:alphas]  = parse.(Float64, strip.(split(a["alphas"], ","))))
    a["g-factors"] === nothing || (kw[:g_factors] = parse.(Float64, strip.(split(a["g-factors"], ","))))
    a["no-noise-stop"]      && (kw[:bisect_stop_at_noise] = false)
    a["no-retry-truncated"] && (kw[:retry_truncated] = false)
    a["no-spectra"]         && (kw[:save_spectra] = false)
    return Q2ConfigV2(; kw...)
end

function main(argv = ARGS)
    a = parse_cli(argv)
    cfg = config_from_args(a)
    validate(cfg)

    println("mode: $(cfg.mode)   alphas: $(cfg.alphas)")
    println("N=$(cfg.N)  realizations=$(cfg.n_realizations)  threads=$(Threads.nthreads())")
    println("Lyapunov: k=$(lyap_k(cfg))  acc_T=$(acc_steps(cfg))  reorth_every=$(cfg.reorth_every)  total_T=$(total_T(cfg))")
    if cfg.mode === :spectrum
        println("gain grid: $(length(cfg.g_factors)) points   (k capped at $(cfg.k_cap))")
    else
        println("bisection: $(length(cfg.bisect_probe_factors)) probes, max $(cfg.bisect_maxiter) iters, rel_tol=$(cfg.bisect_rel_tol)")
    end
    println("eigen curve: $(cfg.eigen_n_points) gains (free)   units: $(length(cfg.alphas)*cfg.n_realizations)")

    if a["dry-run"]
        println("\n--dry-run: nothing computed.")
        return 0
    end

    out = run_sweep_v2(cfg; resume_dir = a["resume"])
    println("\nDone. Results: $(out.outdir)")
    println("units rows: $(size(out.units,1))   counts rows: $(size(out.counts,1))")
    if cfg.mode === :mle && !isempty(out.delta)   # :spectrum does not bisect, so delta is all NaN
        println("\n--- transition gap by alpha (median + bootstrap CI) ---")
        show(out.delta; allrows = true, allcols = true)
        println()
    end
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
