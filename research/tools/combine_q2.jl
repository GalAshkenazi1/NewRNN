#!/usr/bin/env julia
# Combine finished Q2 v3 runs that differ only in which alphas they swept.
#
#   julia --project=. tools/combine_q2.jl --out <DIR> <RUN1> <RUN2> ...
#   julia --project=. tools/combine_q2.jl --all            # every v3 production run
#   julia --project=. tools/combine_q2.jl --all --dry-run
#
# WHY THIS FILE EXISTS. results_combined/q2v3_combined_20261125/README.md says "Delete this
# directory and it rebuilds in seconds from the two sources" and describes the assertions
# the build makes -- but the thing that rebuilds it was never written, so the claim could
# not be acted on. The consequence showed up immediately: results_alpha_fill2 (8 alphas,
# 1200 units) finished two hours after the merge was hand-built and was never folded in,
# so the combined directory covers 15 of the 23 alphas now on disk while
# studies/gain_transition/make_figures.py and the four scripts in notes/claude/ all read it
# as if it were complete.
#
# DERIVED, NOT SIMULATED. Nothing here re-measures anything. units.csv and eigen_curve.csv
# are concatenations; probes/ are symlinks into the sources, which are never written to.

using CSV, DataFrames, JSON, Dates, ArgParse, Printf

const V3 = abspath(joinpath(@__DIR__, "..", "studies", "q2_critical_gain", "v3"))

"Every finished v3 production run: has units.csv AND state.json (the resume ledger that
only a simulated run writes -- its absence is what marks a derived directory)."
function production_runs()
    out = String[]
    for root in ("results", "results_alpha_fill", "results_alpha_fill2")
        d = joinpath(V3, root)
        isdir(d) || continue
        for r in sort(readdir(d))
            p = joinpath(d, r)
            isfile(joinpath(p, "units.csv")) && isfile(joinpath(p, "state.json")) && push!(out, p)
        end
    end
    return out
end

read_config(run) = JSON.parsefile(joinpath(run, "config.json"))

"""
Assert the merge is legitimate instead of assuming it.

Two runs may be concatenated only if every measurement setting matches. `alphas` and
`output_root` are allowed to differ -- those are what makes them different runs -- and
`started`/`fingerprint` are per-run bookkeeping. Anything else differing means the two
halves measured different things, and a table that silently concatenated them would read
as one experiment while being two.
"""
function assert_mergeable(runs::Vector{String})
    IGNORE = Set(["alphas", "output_root", "started", "started_at", "fingerprint",
                  "hostname", "threads", "nthreads"])
    ref = read_config(runs[1]); refc = get(ref, "config", ref)
    seen = Dict{Float64,String}()
    for run in runs
        c = read_config(run); cc = get(c, "config", c)
        for k in union(keys(refc), keys(cc))
            k in IGNORE && continue
            get(refc, k, nothing) == get(cc, k, nothing) || error(
                "cannot merge: `$k` differs between\n  $(runs[1])  => $(get(refc,k,nothing))\n" *
                "  $run  => $(get(cc,k,nothing))")
        end
        for a in Float64.(cc["alphas"])
            haskey(seen, a) && error(
                "cannot merge: alpha $a appears in both\n  $(seen[a])\n  $run\n" *
                "Overlapping alphas would double-count networks in every per-alpha statistic.")
            seen[a] = run
        end
    end
    return sort(collect(keys(seen)))
end

function combine(runs::Vector{String}, outdir::String; dry_run::Bool = false)
    length(runs) >= 2 || error("need at least two runs to combine")
    for r in runs
        isdir(r) || error("no such run: $r")
    end
    alphas = assert_mergeable(runs)

    units = vcat([CSV.read(joinpath(r, "units.csv"), DataFrame) for r in runs]...)
    ecurv = vcat([CSV.read(joinpath(r, "eigen_curve.csv"), DataFrame) for r in runs]...)
    nprobe = sum(length(readdir(joinpath(r, "probes"))) for r in runs if isdir(joinpath(r, "probes")))

    println("sources      : ", length(runs))
    for r in runs
        c = get(read_config(r), "config", Dict());
        @printf("  %-58s %2d alphas\n", relpath(r, dirname(V3)), length(get(c, "alphas", [])))
    end
    println("alphas       : ", length(alphas), "  ", join(alphas, ", "))
    println("units        : ", nrow(units))
    println("eigen_curve  : ", nrow(ecurv))
    println("probes       : ", nprobe)
    println("out          : ", outdir)
    if dry_run
        println("\n--dry-run: nothing written.")
        return (; outdir, n_units = nrow(units), alphas)
    end

    mkpath(joinpath(outdir, "probes"))
    CSV.write(joinpath(outdir, "units.csv"), units)
    CSV.write(joinpath(outdir, "eigen_curve.csv"), ecurv)

    # Symlinks, not copies: the probes are 100+ MB and the sources are the authority. A
    # copy would make the combined directory a second place where a probe can be edited.
    nlink = 0
    for r in runs
        pd = joinpath(r, "probes"); isdir(pd) || continue
        for f in readdir(pd)
            dst = joinpath(outdir, "probes", f)
            ispath(dst) && rm(dst)
            symlink(abspath(joinpath(pd, f)), dst)
            nlink += 1
        end
    end

    cfg = read_config(runs[1])
    cc = get(cfg, "config", cfg)
    cc["alphas"] = alphas
    cc["output_root"] = abspath(outdir)
    haskey(cfg, "config") ? (cfg["config"] = cc) : (cfg = cc)
    cfg["combined_from"] = [abspath(r) for r in runs]
    cfg["combined_at"] = string(now())
    cfg["derived"] = true
    open(joinpath(outdir, "config.json"), "w") do io
        JSON.print(io, cfg, 2)
    end

    open(joinpath(outdir, "README.md"), "w") do io
        println(io, "# Q2 v3 — combined run\n")
        println(io, "**DERIVED, NOT SIMULATED.** Built by `tools/combine_q2.jl` on ",
                    Dates.format(now(), "yyyy-mm-dd HH:MM"), ". `units.csv` and ",
                    "`eigen_curve.csv` are concatenations of the runs below; `probes/` are ",
                    "symlinks into them. The sources are never written to, so deleting this ",
                    "directory loses nothing — rebuild with:\n")
        println(io, "```\njulia --project=. tools/combine_q2.jl --all\n```\n")
        println(io, "There is deliberately **no `state.json`** here: that file is a resume ",
                    "ledger written only by a run that actually simulated, and its absence ",
                    "is how a derived directory is told from a measured one.\n")
        println(io, "| source | alphas | units |")
        println(io, "|---|---|---|")
        for r in runs
            c = get(read_config(r), "config", Dict())
            as = Float64.(get(c, "alphas", []))
            n = nrow(CSV.read(joinpath(r, "units.csv"), DataFrame))
            println(io, "| `", relpath(r, outdir), "` | ", join(as, ", "), " | ", n, " |")
        end
        println(io, "\n**The merge is asserted, not assumed.** Every config key except ",
                    "`alphas`, `output_root` and per-run bookkeeping must match across ",
                    "sources, and the alpha sets must be disjoint; otherwise the build ",
                    "raises. Probe filenames are keyed on alpha, so the symlinks cannot collide.\n")
        println(io, "- alphas: ", length(alphas), " — ", join(alphas, ", "))
        println(io, "- units: ", nrow(units))
        println(io, "- eigen_curve rows: ", nrow(ecurv))
        println(io, "- probe symlinks: ", nlink)
    end

    println("\nwrote ", outdir, "  (", nlink, " probe symlinks)")
    println("figures:\n  julia --project=. -e 'include(\"research/pipeline/landmarks/src/v3/src/plots.jl\"); ",
            "generate_run_figures_v3(\"", outdir, "\"); ",
            "generate_run_figures_v3(\"", outdir, "\"; rule=:seboot)'")
    return (; outdir, n_units = nrow(units), alphas)
end

function main()
    s = ArgParseSettings(description = "Combine finished Q2 v3 runs into one derived directory.")
    @add_arg_table! s begin
        "--out";     arg_type = String; default = nothing
        "--all";     action = :store_true; help = "use every finished v3 production run"
        "--dry-run"; action = :store_true
        "runs";      nargs = '*'; arg_type = String
    end
    a = parse_args(s)
    runs = a["all"] ? production_runs() : String[abspath(r) for r in a["runs"]]
    if a["all"]
        # The three 18-unit pilots have state.json too, so filter by size: a production run
        # is 150 realizations, a pilot is 2.
        runs = filter(r -> nrow(CSV.read(joinpath(r, "units.csv"), DataFrame)) > 100, runs)
    end
    out = a["out"] === nothing ?
          joinpath(V3, "results_combined", "q2v3_combined_" * Dates.format(now(), "yyyymmdd")) :
          abspath(a["out"])
    combine(runs, out; dry_run = a["dry-run"])
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
