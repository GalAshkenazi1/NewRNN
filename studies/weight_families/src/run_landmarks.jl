#!/usr/bin/env julia
# run_landmarks.jl — measure g*_eig and g*_MLE for a weight family that is not alpha-stable.
#
#   # pilot: one realization per parameter value, ~7 min each
#   julia --project=. -t 10 studies/weight_families/src/run_landmarks.jl \
#       --family lognormal --params 0.5,1.0,1.5 --n-realizations 1
#
#   # the full run — RESUME the pilot's directory, the pilot becomes realization 1
#   julia --project=. -t 10 studies/weight_families/src/run_landmarks.jl \
#       --family lognormal --params 0.5,1.0,1.5 --n-realizations 8 --resume DIR
#
# --dry-run prints the resolved config and exits without simulating.
#
# The measurement is Q2 v3's, called through `run_sweep_v3(cfg; build_rnn = ...)`. `--params`
# becomes `cfg.alphas`, so `units.csv` keeps v3's exact 53-column schema and Q1 reads it with
# no changes; the `alpha` column holds this family's shape parameter and `family.json` says
# which parameter that is.
#
# `verify_against_v2` is forced off: v2's radii are N=2000 alpha-stable and cannot match.

include(joinpath(@__DIR__, "families.jl"))
using ArgParse, Printf

const DEFAULT_OUTPUT_ROOT = abspath(joinpath(@__DIR__, "..", "results"))

function parse_cli(argv)
    s = ArgParseSettings(prog = "run_landmarks.jl",
                         description = "Landmarks for non-alpha-stable weight families")
    @add_arg_table! s begin
        "--family";         arg_type = String; required = true
        "--params";         arg_type = String; default = ""
        "--N";              arg_type = Int;    default = 3025
        "--n-realizations"; arg_type = Int;    default = 8
        "--side";           arg_type = Int;    default = 55
        "--lambda";         arg_type = Float64; default = 1.0
        "--sigma";          arg_type = Float64; default = 1.0
        "--master-seed";    arg_type = Int;    default = MASTER_SEED
        "--mle-acc-T";      arg_type = Int;    default = 5_000
        "--output-root";    arg_type = String; default = DEFAULT_OUTPUT_ROOT
        "--resume";         arg_type = String; default = ""
        "--dry-run";        action = :store_true
    end
    return parse_args(argv, s)
end

function main(argv = ARGS)
    a = parse_cli(argv)
    family = a["family"]
    family in FAMILIES || error("unknown --family $(repr(family)); have: $(join(FAMILIES, ", "))")

    # `gauss` has no shape parameter; 0.0 is a placeholder axis of length one so the unit grid
    # and the resume key still work. It is recorded in family.json as such.
    params = isempty(a["params"]) ?
             (family == "gauss" ? [0.0] : error("--params is required for family $family")) :
             parse.(Float64, split(a["params"], r"[,\s]+"; keepempty = false))
    # c is a share of mean-square. Measured: the sum has no chaos onset above c ~ 0.05, so a
    # value past that costs ~20 min per unit to discover there is nothing to bracket.
    if is_spatial_family(family)
        all(p -> 0 <= p <= 1, params) || error("c must lie in [0,1], got $params")
        any(p -> p > 0.05, params) &&
            @warn "c > 0.05: the spatial sum freezes above g*_eig there and no g*_MLE exists" params
    end

    opts = (; side = a["side"], lambda = a["lambda"], sigma = a["sigma"])
    build = make_build_rnn(family, a["N"], opts)       # throws early on side^2 != N

    cfg = validate(Q2ConfigV3(; alphas = params, N = a["N"],
                              n_realizations = a["n-realizations"],
                              mle_acc_T = a["mle-acc-T"],
                              master_seed = a["master-seed"],
                              seed_salt = seed_salt_for(family),
                              output_root = a["output-root"],
                              verify_against_v2 = false))

    meta = Dict{String,Any}(
        "family"      => family,
        "param_name"  => family == "gauss" ? "none" :
                         family == "lognormal" ? "sigma" : "c",
        "params"      => params,
        "side"        => opts.side,
        "lambda"      => opts.lambda,
        "sigma_fixed" => family == "lognormal_plus_spatial" ? opts.sigma : nothing,
        "seed_salt"   => cfg.seed_salt,
        "periodic"    => true)

    println("="^88)
    @printf("family             : %s\n", family)
    @printf("shape parameter    : %s = %s\n", meta["param_name"], string(params))
    family == "lognormal_plus_spatial" && @printf("sigma (held fixed) : %.3f\n", opts.sigma)
    is_spatial_family(family) && @printf("sheet              : %d x %d periodic, lambda = %.3f\n",
                                  opts.side, opts.side, opts.lambda)
    @printf("N                  : %d\n", cfg.N)
    @printf("units              : %d params x %d realizations = %d\n",
            length(params), cfg.n_realizations, length(params) * cfg.n_realizations)
    @printf("seed_salt          : %d\n", cfg.seed_salt)
    @printf("fingerprint        : %s\n", config_fingerprint(cfg))
    @printf("threads            : %d\n", Threads.nthreads())
    println("="^88)

    a["dry-run"] && (println("\n--dry-run: nothing simulated."); return)

    t0 = time()
    res = run_sweep_v3(cfg; resume_dir = isempty(a["resume"]) ? nothing : a["resume"],
                       build_rnn = build)
    el = time() - t0

    # Written after the sweep, because run_sweep_v3 owns the output directory. Without it the
    # run records a numeric `alpha` column with no statement of what that number means.
    open(joinpath(res.outdir, "family.json"), "w") do io
        JSON.print(io, meta, 2)
    end

    u = res.units
    if nrow(u) > 0
        excl = [coalesce(x, false) for x in u.excluded]
        why  = [string(coalesce(x, "")) for x in u.exclusion_reason]
        @printf("\nMEASURED: %.1f evals/unit, %.2f h wall for %d units\n",
                sum(u.n_evals) / nrow(u), el / 3600, nrow(u))
        @printf("excluded: %d of %d\n", count(excl), nrow(u))
        for r in EXCLUSION_PRIORITY
            n = count(==(r), why); n > 0 && @printf("   %-22s %d\n", r, n)
        end
        println("\nmedian g*_MLE/g*_eig by $(meta["param_name"]) (kept units):")
        for gp in groupby(u[.!excl, :], :alpha)
            v = [x for x in gp.ratio if isfinite(x)]
            @printf("   %-6s %-6g  ratio %.4f   g*_eig %.5g   g*_MLE %.5g   (n=%d)\n",
                    meta["param_name"], first(gp.alpha),
                    isempty(v) ? NaN : median(v),
                    median(gp.g_star_eig), median([x for x in gp.g_star_mle if isfinite(x)]),
                    length(v))
        end
    end
    println("\noutdir: ", res.outdir)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
