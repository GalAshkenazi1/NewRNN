#!/usr/bin/env julia
# run.jl — CLI for the Q1 D(M) study.
#
#   # smoke test: whole path in seconds, tiny N
#   julia --project=. -t 4 studies/q1_dimensionality/v1/src/run.jl --smoke
#
#   # pilot: measure tau at the landmark gains, then report the stride/T it implies
#   julia --project=. -t 18 studies/q1_dimensionality/v1/src/run.jl --pilot
#
#   # the demo sweep
#   julia --project=. -t 18 studies/q1_dimensionality/v1/src/run.jl --sweep \
#       --stride 10 --n-record 20000
#
#   # resume / inspect
#   julia --project=. -t 18 studies/q1_dimensionality/v1/src/run.jl --sweep --resume DIR
#   julia --project=. studies/q1_dimensionality/v1/src/run.jl --dry-run
#
# Output: studies/q1_dimensionality/v1/results/q1_<timestamp>/ (gitignored).
# Only metric rows are written -- no trajectories.

using ArgParse

include(joinpath(@__DIR__, "q1auto.jl"))
include(joinpath(@__DIR__, "pilot.jl"))

parse_floats(s) = [parse(Float64, strip(x)) for x in split(s, ",") if !isempty(strip(x))]
parse_ints(s)   = [parse(Int,     strip(x)) for x in split(s, ",") if !isempty(strip(x))]

function parse_cli(argv = ARGS)
    s = ArgParseSettings(prog = "run.jl",
        description = "Q1: dimensionality D(M) vs observed fraction, across the critical window.")
    @add_arg_table! s begin
        "--sweep";          action = :store_true; help = "run the D(M) sweep"
        "--pilot";          action = :store_true; help = "measure tau at the landmark gains"
        "--smoke";          action = :store_true; help = "tiny end-to-end run (seconds)"
        "--dry-run";        action = :store_true; help = "print the resolved config and a ladder, then exit"
        "--resume";         arg_type = String;  default = nothing; help = "resume a run directory"
        # grid
        "--alphas";         arg_type = String;  default = nothing; help = "comma-separated"
        "--N";              arg_type = Int;     default = nothing
        "--n-realizations"; arg_type = Int;     default = nothing
        "--n-repeats";      arg_type = Int;     default = nothing; help = "index permutations per realization"
        "--m-values";       arg_type = String;  default = nothing; help = "comma-separated, ascending"
        # weight family (src/weight_families.jl). --alphas carries this family's shape
        # parameter: alpha for levy, sigma for lognormal, lambda for the spatial sums.
        "--family";         arg_type = String;  default = nothing; help = "one of FAMILY_NAMES (levy, gauss, lognormal, *_plus_spatial, dog_spatial, sparse_dale, mult_spatial)"
        "--family-side";    arg_type = Int;     default = nothing; help = "spatial sums: sheet side, side^2 must equal N"
        "--family-lambda";  arg_type = Float64; default = nothing; help = "spatial sums: exp(-r/lambda) decay length"
        "--family-sigma";   arg_type = Float64; default = nothing; help = "lognormal_plus_spatial: the tail, held fixed"
        "--family-lambda2"; arg_type = Float64; default = nothing; help = "dog_spatial: surround width, held fixed"
        "--family-degree";  arg_type = Float64; default = nothing; help = "sparse_dale: mean in-degree, held fixed"
        "--family-exc-frac"; arg_type = Float64; default = nothing; help = "sparse_dale: excitatory fraction, held fixed"
        # drive / sampling
        "--autonomous";     action = :store_true; help = "no input at all (the default here)"
        "--driven";         action = :store_true; help = "v1's white-noise drive, as a control"
        "--x0-scale";       arg_type = Float64; default = nothing; help = "autonomous initial state scale"
        "--extra-chaotic";  arg_type = String;  default = nothing; help = "comma-separated x g*_MLE, appended as rungs 15.."
        "--sigma";          arg_type = Float64; default = nothing; help = "driven mode only"
        "--warmup-T";       arg_type = Int;     default = nothing
        "--stride";         arg_type = Int;     default = nothing
        "--n-record";       arg_type = Int;     default = nothing
        # metrics
        "--pr-n-pairs";     arg_type = Int;     default = nothing
        "--pr-gap";         arg_type = Int;     default = nothing
        "--slope-k-max";    arg_type = Int;     default = nothing; help = "FIXED fit range (SVCA-4)"
        "--svca-block-len"; arg_type = Int;     default = nothing
        "--svca-split-rounds"; arg_type = Int;  default = nothing
        "--no-metrics";     action = :store_true;
            help = "simulate and record only; skip the (M, repeat) ladder (recompute it later \
                    from the recordings with research/pipeline/metrics/run_metrics.jl)"
        # plumbing
        "--q2-run-dir";     arg_type = String;  default = nothing
        "--q2-v3-run-dir";  arg_type = String;  default = nothing
        "--master-seed";    arg_type = Int;     default = nothing
        "--tag";            arg_type = String;  default = "q1auto"
        "--blas-threads";   arg_type = Int;     default = 1; help = "BLAS threads per worker"
        "--save-trajectories"; action = :store_true;
            help = "record every unit's X to data/<run>/rec/ (160 MB per unit at N=2000, n_record=10000)"
        "--data-root"; arg_type = String; default = nothing
            help = "write recordings somewhere other than data/ (for scratch runs)"
    end
    return parse_args(argv, s)
end

const FLAG_TO_FIELD = Dict(
    "alphas" => :alphas, "N" => :N, "n-realizations" => :n_realizations,
    "n-repeats" => :n_repeats, "m-values" => :m_values,
    "sigma" => :sigma, "warmup-T" => :warmup_T, "stride" => :stride, "n-record" => :n_record,
    "pr-n-pairs" => :pr_n_pairs, "pr-gap" => :pr_gap, "slope-k-max" => :slope_k_max,
    "svca-block-len" => :svca_block_len, "svca-split-rounds" => :svca_n_split_rounds,
    "q2-run-dir" => :q2_run_dir, "q2-v3-run-dir" => :q2_v3_run_dir,
    "master-seed" => :master_seed, "x0-scale" => :x0_scale,
    "family" => :family, "family-side" => :family_side,
    "family-lambda" => :family_lambda, "family-sigma" => :family_sigma, "family-lambda2" => :family_lambda2,
    "family-degree" => :family_degree, "family-exc-frac" => :family_exc_frac,
    "extra-chaotic" => :extra_chaotic_factors,
)

function build_config(a)
    kw = Dict{Symbol,Any}()
    for (flag, field) in FLAG_TO_FIELD
        v = a[flag]
        v === nothing && continue
        kw[field] = field === :alphas                ? parse_floats(v) :
                    field === :extra_chaotic_factors ? parse_floats(v) :
                    field === :m_values              ? parse_ints(v)   : v
    end
    # --autonomous is the default; --driven is the explicit opt-out (v1's behaviour, as a control).
    a["driven"] && a["autonomous"] &&
        error("--autonomous and --driven are mutually exclusive")
    a["save-trajectories"] && (kw[:save_trajectories] = true)
    a["no-metrics"]         && (kw[:compute_metrics] = false)
    a["data-root"] === nothing || set_data_root!(a["data-root"])
    a["driven"]     && (kw[:autonomous] = false)
    a["autonomous"] && (kw[:autonomous] = true)
    if a["smoke"]
        # Small enough to finish in seconds, but every code path is exercised: both PR kinds,
        # both SVCA metrics (M >= 64 is present), nesting, repeats, resume, CSV schema.
        merge!(kw, Dict{Symbol,Any}(
            :N => 200, :alphas => [1.5, 2.0], :n_realizations => 2, :n_repeats => 2,
            :m_values => [8, 32, 64, 200], :warmup_T => 200, :stride => 2, :n_record => 1500,
            :pr_n_pairs => 2, :pr_gap => 20, :svca_block_len => 20, :tau_n_probe => 16,
            :allow_n_mismatch => true))
    end
    return Q1Config(; kw...)
end

function main(argv = ARGS)
    a = parse_cli(argv)
    BLAS.set_num_threads(a["blas-threads"])
    cfg = build_config(a)
    validate(cfg)

    # The family and what `alphas` means under it, stated before anything runs: a sweep
    # pointed at the wrong family records networks whose landmarks were never measured, and
    # nothing downstream would notice.
    # `alphas` carries whatever the family's swept parameter is, and the three cases are
    # not interchangeable: c is a share of mean-square, lambda is a distance. Saying "c"
    # over a lambda sweep is how a reader mistakes 2.0 for 200% of the weight budget.
    pname = cfg.family == "levy" ? "alpha" : cfg.family == "lognormal" ? "sigma" :
            cfg.family == "gauss" ? "(none)" :
            is_mixing_family(cfg.family) ? "c" : "lambda"
    print("family: ", cfg.family, "   ", pname, ": ", cfg.alphas)
    needs_sheet(cfg.family) &&
        print("   sheet=", cfg.family_side, "x", cfg.family_side)
    is_mixing_family(cfg.family) &&
        print("   kernel lambda=", cfg.family_lambda,
              cfg.family == "dog_spatial" ? "/$(cfg.family_lambda2)" : "")
    cfg.family == "sparse_dale" &&
        print("   degree=", cfg.family_degree, "  E:I=",
              round(Int, 100 * cfg.family_exc_frac), ":",
              round(Int, 100 * (1 - cfg.family_exc_frac)))
    cfg.family == "lognormal_plus_spatial" && print("   sigma(fixed)=", cfg.family_sigma)
    println()
    println("alphas: ", cfg.alphas, "   N=", cfg.N, "   realizations=", cfg.n_realizations)
    println("gains/realization: ", n_gains(cfg), "   units: ",
            length(cfg.alphas) * cfg.n_realizations * n_gains(cfg))
    println(cfg.compute_metrics ?
            "M: $(cfg.m_values)   repeats: $(cfg.n_repeats)   metric evals/unit: " *
            string(cfg.n_repeats * length(cfg.m_values)) :
            "metrics: NONE (--no-metrics) -- recording only, ladder deferred to run_metrics.jl")
    println(cfg.autonomous ?
            "drive: NONE (autonomous), x0_scale=$(cfg.x0_scale)" :
            "drive: white noise sigma=$(cfg.sigma)")
    println("sampling: warmup=", cfg.warmup_T,
            "   stride=", cfg.stride, "   recorded=", cfg.n_record,
            "   total_T=", total_T(cfg))
    println("SVCA: fixed k range 1..", cfg.slope_k_max, " at every M (floors: ev>=",
            cfg.m_floor_explained, ", slope>=", cfg.m_floor_slope, ")")
    println("threads=", Threads.nthreads(), "  BLAS=", BLAS.get_num_threads(),
            "  buffers=", round(2 * cfg.N * cfg.n_record * 8 / 2^30; digits = 2),
            " GiB/worker")

    if a["dry-run"]
        lm = load_landmarks(cfg)
        a0, r0 = first(cfg.alphas), 1
        if haskey(lm, (a0, r0))
            e = lm[(a0, r0)]
            gs, us, rg, lab = gain_ladder(cfg, e.g_eig, e.g_mle)
            println("\nexample ladder (alpha=$a0, r=$r0, ratio=",
                    round(e.g_mle / e.g_eig; digits = 3), "):")
            for i in eachindex(gs)
                println("  ", rpad(lab[i], 12), " g=", rpad(round(gs[i]; digits = 5), 10),
                        " u=", round(us[i]; digits = 3))
            end
        end
        println("\n--dry-run: nothing computed.")
        return
    end

    if a["pilot"]
        df = run_pilot(cfg)
        # Exit non-zero if the autonomous network has activity almost nowhere. The launcher gates
        # the sweep on this: a few dead rungs are the expected result and are kept on purpose, but
        # if fewer than three rungs are alive there is no D(g) curve to draw and the 2 h sweep
        # would only confirm it expensively.
        if cfg.autonomous
            live = length(unique(df[.!df.collapsed, :gain_index]))
            println("\nviable rungs: $live of $(n_gains(cfg))")
            if live < 3
                @error "fewer than 3 viable rungs; refusing to green-light the sweep" live
                exit(2)
            end
        end
    elseif a["sweep"] || a["smoke"]
        run_sweep(cfg; tag = a["smoke"] ? "smoke" : a["tag"], resume_dir = a["resume"])
    else
        println("\nnothing to do: pass --sweep, --pilot, --smoke or --dry-run.")
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
