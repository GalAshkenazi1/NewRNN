#!/usr/bin/env julia
# run.jl — command-line entry for the Q2 v3 sweep.
#
#   # pre-flight (always do this first; it is free)
#   julia --project=. -t 4 research/pipeline/landmarks/src/v3/src/verify.jl --full
#
#   # pilot: 2 realizations x 9 alpha, saturated-thread timing, ~20 min
#   julia --project=. -t 18 research/pipeline/landmarks/src/v3/src/run.jl --n-realizations 2
#
#   # the full run (~31 h on 18 threads), resumable
#   julia --project=. -t 18 research/pipeline/landmarks/src/v3/src/run.jl
#   julia --project=. -t 18 research/pipeline/landmarks/src/v3/src/run.jl --resume DIR
#
#   # figures, after the run
#   julia --project=. -e 'include("research/pipeline/landmarks/src/v3/src/plots.jl");
#       generate_run_figures_v3("DIR"); generate_run_figures_v3("DIR"; rule=:seboot)'
#
# --dry-run prints the resolved config and the projected cost, and exits without simulating.

include(joinpath(@__DIR__, "q2.jl"))
using ArgParse, Printf

# Measured on this box at acc_T = 5000: v2's state.json gives 1041.8 s/unit over 12.65 evals, and
# study 1's per-run `secs` agrees. Scaled linearly in acc_T, which is what the Lyapunov loop costs.
const THREAD_SEC_PER_EVAL_AT_5000 = 82.0

function parse_cli(argv)
    s = ArgParseSettings(prog = "run.jl", description = "Q2 v3 — resolved-sign chaos onset")
    @add_arg_table! s begin
        "--alphas";            arg_type = String; default = ""
        "--N";                 arg_type = Int
        "--n-realizations";    arg_type = Int
        "--n-pilot";           arg_type = Int
        "--mle-k";             arg_type = Int
        "--reorth-every";      arg_type = Int
        "--warmup-T";          arg_type = Int
        "--align-T";           arg_type = Int
        "--mle-acc-T";         arg_type = Int
        "--n-blocks";          arg_type = Int
        "--boot-n";            arg_type = Int
        "--mle-threshold";     arg_type = Float64
        "--se-floor";          arg_type = Float64
        "--se-mult";           arg_type = Float64
        "--band-frac";         arg_type = Float64
        "--bisect-maxiter";    arg_type = Int
        "--bisect-rel-tol";    arg_type = Float64
        "--bisect-max-extensions"; arg_type = Int
        "--n-retest-starts";   arg_type = Int
        "--no-retest-split";   action = :store_true
        "--eigenmass-p";       arg_type = Float64
        "--master-seed";       arg_type = Int
        "--output-root";       arg_type = String
        "--v2-units-csv";      arg_type = String
        "--no-dual-rule";      action = :store_true
        "--no-probes";         action = :store_true
        "--no-verify-v2";      action = :store_true
        "--keep-non-monotone"; action = :store_true
        "--keep-no-crossing";  action = :store_true
        "--keep-inconsistent"; action = :store_true
        "--resume";            arg_type = String; default = ""
        "--dry-run";           action = :store_true
    end
    return parse_args(argv, s)
end

const FLAG_TO_FIELD = Dict(
    "N" => :N, "n-realizations" => :n_realizations, "n-pilot" => :n_pilot, "mle-k" => :mle_k,
    "reorth-every" => :reorth_every, "warmup-T" => :warmup_T, "align-T" => :align_T,
    "mle-acc-T" => :mle_acc_T, "n-blocks" => :n_blocks, "boot-n" => :boot_n,
    "mle-threshold" => :mle_threshold, "se-floor" => :se_floor, "se-mult" => :se_mult,
    "band-frac" => :band_frac, "bisect-maxiter" => :bisect_maxiter,
    "bisect-rel-tol" => :bisect_rel_tol, "bisect-max-extensions" => :bisect_max_extensions,
    "n-retest-starts" => :n_retest_starts,
    "eigenmass-p" => :eigenmass_p, "master-seed" => :master_seed,
    "output-root" => :output_root, "v2-units-csv" => :v2_units_csv,
)

function build_config(a)
    kw = Dict{Symbol,Any}()
    for (flag, field) in FLAG_TO_FIELD
        v = get(a, flag, nothing)
        v === nothing || (kw[field] = v)
    end
    isempty(a["alphas"]) || (kw[:alphas] = parse.(Float64, split(a["alphas"], r"[,\s]+"; keepempty = false)))
    a["no-dual-rule"]      && (kw[:dual_rule] = false)
    a["no-probes"]         && (kw[:save_probes] = false)
    a["no-verify-v2"]      && (kw[:verify_against_v2] = false)
    a["keep-non-monotone"] && (kw[:exclude_non_monotone] = false)
    a["keep-no-crossing"]  && (kw[:exclude_no_crossing] = false)
    a["keep-inconsistent"] && (kw[:exclude_inconsistent] = false)
    a["no-retest-split"]   && (kw[:retest_start_split] = false)
    return validate(Q2ConfigV3(; kw...))
end

"""
    project_cost(cfg) -> NamedTuple

Projected wall clock, from the per-evaluation cost measured on this box.

The eval count is the honest unknown: 8 ladder probes plus roughly 6-9 bisection steps under
`band_frac`, plus whatever the se_boot pass adds beyond what the constant rule already measured.
The pilot replaces this estimate with a measurement, which matters -- study 1 recorded that an
unsaturated pilot was 4.5x optimistic on this machine.
"""
function project_cost(cfg::Q2ConfigV3)
    n_units = length(cfg.alphas) * cfg.n_realizations
    evals = 8 + 8 + (cfg.dual_rule ? 1.5 : 0.0)
    per_eval = THREAD_SEC_PER_EVAL_AT_5000 * cfg.mle_acc_T / 5000
    thread_h = n_units * evals * per_eval / 3600
    return (; n_units, evals, per_eval, thread_h, wall_h = thread_h / max(Threads.nthreads(), 1))
end

function main(argv = ARGS)
    a = parse_cli(argv)
    cfg = build_config(a)
    c = project_cost(cfg)

    println("="^88)
    println("Q2 v3 — resolved-sign chaos onset")
    println("="^88)
    @printf("  threads            : %d\n", Threads.nthreads())
    @printf("  alphas             : %s\n", join(cfg.alphas, ", "))
    @printf("  N / realizations   : %d / %d   (%d units)\n", cfg.N, cfg.n_realizations, c.n_units)
    @printf("  acc_T / total_T    : %d / %d\n", cfg.mle_acc_T, total_T(cfg))
    @printf("  record_every       : %d  (= %d blocks, multiple of reorth_every=%d)\n",
            record_every_for(cfg), div(cfg.mle_acc_T, record_every_for(cfg)), cfg.reorth_every)
    @printf("  threshold          : %g   (se variant: max(%g*se_boot, %g), dual=%s)\n",
            cfg.mle_threshold, cfg.se_mult, cfg.se_floor, cfg.dual_rule)
    @printf("  band_frac / maxiter: %g / %d\n", cfg.band_frac, cfg.bisect_maxiter)
    @printf("  master_seed        : %d%s\n", cfg.master_seed,
            cfg.master_seed == MASTER_SEED ? "  (matches the published v2 run)" :
            "  !! DIFFERS from v2's $(MASTER_SEED) — networks will NOT be v2's")
    @printf("  fingerprint        : %s\n", config_fingerprint(cfg))
    @printf("  projected cost     : ~%.1f evals/unit, ~%.0f thread-h, ~%.1f h wall\n",
            c.evals, c.thread_h, c.wall_h)
    println("="^88)

    a["dry-run"] && (println("\n--dry-run: nothing simulated."); return)

    t0 = time()
    res = run_sweep_v3(cfg; resume_dir = isempty(a["resume"]) ? nothing : a["resume"])
    el = time() - t0

    u = res.units
    if nrow(u) > 0
        # CSV reads an empty `exclusion_reason` back as `missing`, and a Bool column that was
        # never true can come back typed oddly, so both are normalised before counting.
        excl = [coalesce(x, false) for x in u.excluded]
        why  = [string(coalesce(x, "")) for x in u.exclusion_reason]
        n_ev = sum(u.n_evals)
        @printf("\nMEASURED: %.1f evals/unit, %.0f thread-s/eval, %.2f h wall for %d units\n",
                n_ev / nrow(u), el * Threads.nthreads() / max(n_ev, 1), el / 3600, nrow(u))
        @printf("excluded: %d of %d (%.1f%%)\n", count(excl), nrow(u),
                100 * count(excl) / nrow(u))
        for r in EXCLUSION_PRIORITY
            n = count(==(r), why)
            n > 0 && @printf("   %-22s %d\n", r, n)
        end
        println("\nmedian g*_MLE/g*_eig by alpha (kept units):")
        for g in groupby(u[.!excl, :], :alpha)
            v = [x for x in g.ratio if isfinite(x)]
            @printf("   α=%-5g  %.4f   (n=%d)\n", first(g.alpha),
                    isempty(v) ? NaN : median(v), length(v))
        end
    end
    println("\nfigures:")
    println("  julia --project=. -e 'include(\"research/pipeline/landmarks/src/v3/src/plots.jl\"); " *
            "generate_run_figures_v3(\"$(res.outdir)\"); " *
            "generate_run_figures_v3(\"$(res.outdir)\"; rule=:seboot)'")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
