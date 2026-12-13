#!/usr/bin/env julia
# Add the single-number correlation dimension to a scaleDep metric set already on disk.
#
#   julia --project=. research/pipeline/metrics/backfill_corr_slope.jl results/metrics/levy_n3000/scaleDep
#
# `d_corr_slope` and its three companions are a pure function of the `c_int_*` and
# `r_min`/`r_max` rows that are already stored -- no trajectory is opened and nothing is
# recomputed, so this is the same answer a 5-hour re-run would give, in seconds. It calls
# the SAME `corr_dim_slope` the metric now calls, so the backfilled rows and any future
# run's rows come from one definition.
#
# Idempotent: a set that already has d_corr_slope rows is left alone unless --force.
using Pkg; Pkg.activate(joinpath(@__DIR__, "..", ".."); io = devnull)
using HeavyRNN, CSV, DataFrames, Printf, JSON, Statistics

const THEILER = 50        # must match the params the set was computed with
const N_R     = 32        # corr_dim
const N_R_PR  = 16        # sdpr

"Pairs counted at Theiler window w over T samples: sum_j max(0, j-1-w)."
n_pairs_for(T::Int, w::Int) = (T - w) * (T - w - 1) ÷ 2

function main()
    isempty(ARGS) && error("usage: backfill_corr_slope.jl <metric set dir> [--force]")
    setdir = abspath(ARGS[1]); force = "--force" in ARGS
    vpath  = joinpath(setdir, "values.csv")
    isfile(vpath) || error("no values.csv in $setdir")

    man = JSON.parsefile(joinpath(setdir, "manifest.json"))
    df  = CSV.read(vpath, DataFrame)
    have_cd = any(==("d_corr_slope"), df.quantity)
    have_pr = any(==("d_pr_limit"), df.quantity)
    if have_cd && have_pr && !force
        println("both backfills already present in $vpath -- nothing to do (--force to redo)")
        return
    end
    force && (df = df[df.quantity .∉ Ref(["d_corr_slope", "d_corr_slope_r2",
                                          "d_corr_slope_r_lo", "d_corr_slope_r_hi",
                                          "d_corr_slope_n"]), :])

    idx = CSV.read(joinpath(@__DIR__, "..", "..", "data", "index.csv"), DataFrame)
    T_of = Dict(r.rec_id => r.T_rec for r in eachrow(idx))

    # --- sdpr: the r -> 0 limit, same deal (derived from the stored d_pr_* curve)
    pr_rows = df[df.metric .== "sdpr", :]
    out_pr = DataFrame()
    if !isempty(pr_rows) && (!any(==("d_pr_limit"), df.quantity) || force)
        force && (df = df[df.quantity .∉ Ref(["d_pr_limit", "d_pr_limit_drift",
                                              "d_pr_limit_r2", "d_pr_limit_r_lo",
                                              "d_pr_limit_r_hi", "d_pr_limit_n"]), :])
        for cell in groupby(pr_rows, [:rec_id, :M, :repeat])
            q = Dict(string(r.quantity) => r.value for r in eachrow(cell))
            template = cell[1, :]
            r_min, r_max = get(q, "r_min", NaN), get(q, "r_max", NaN)
            D = [get(q, "d_pr_$k", NaN) for k in 1:N_R_PR]
            r = (isfinite(r_min) && isfinite(r_max) && r_min > 0 && r_max > r_min) ?
                exp.(range(log(r_min), log(r_max), length = N_R_PR)) : fill(NaN, N_R_PR)
            lim = isfinite(r[1]) ? sdpr_limit(r, D) :
                  (value = NaN, drift = NaN, r2 = NaN, r_lo = NaN, r_hi = NaN, n_points = 0)
            for (name, v) in ("d_pr_limit" => lim.value, "d_pr_limit_drift" => lim.drift,
                              "d_pr_limit_r2" => lim.r2, "d_pr_limit_r_lo" => lim.r_lo,
                              "d_pr_limit_r_hi" => lim.r_hi,
                              "d_pr_limit_n" => float(lim.n_points))
                push!(out_pr, merge(NamedTuple(template), (quantity = name, value = v)))
            end
        end
        g = out_pr[(out_pr.quantity .== "d_pr_limit") .& isfinite.(out_pr.value), :value]
        d = out_pr[(out_pr.quantity .== "d_pr_limit_drift") .& isfinite.(out_pr.value), :value]
        @printf("sdpr : %d cells fitted; limit median %.2f  range %.2f..%.2f ; |drift| median %.3f\n",
                length(g), median(g), minimum(g), maximum(g), median(abs.(d)))
    end

    cd_rows = df[df.metric .== "corr_dim", :]
    isempty(cd_rows) && error("no corr_dim rows in $vpath")
    cells = (have_cd && !force) ? [] : groupby(cd_rows, [:rec_id, :M, :repeat])
    out = DataFrame()
    isempty(cells) && (println("corr_dim already backfilled; skipping"); @goto write_out)
    println("corr_dim cells: ", length(cells))
    n_fit_ok = 0
    for cell in cells
        q = Dict(string(r.quantity) => r.value for r in eachrow(cell))
        template = cell[1, :]
        r_min, r_max = get(q, "r_min", NaN), get(q, "r_max", NaN)
        C = [get(q, "c_int_$k", NaN) for k in 1:N_R]
        # the radius grid is log-spaced between r_min and r_max; this is how the registry
        # says to rebuild it, and the reason only the two ends are stored.
        r = (isfinite(r_min) && isfinite(r_max) && r_min > 0 && r_max > r_min) ?
            exp.(range(log(r_min), log(r_max), length = N_R)) : fill(NaN, N_R)

        T = get(T_of, template.rec_id, 0)
        fit = (isfinite(r[1]) && T > THEILER + 2) ?
              corr_dim_slope(r, C; n_pairs = n_pairs_for(T, THEILER)) :
              (slope = NaN, r2 = NaN, r_lo = NaN, r_hi = NaN, n_points = 0)
        isfinite(fit.slope) && (n_fit_ok += 1)

        for (name, v) in ("d_corr_slope" => fit.slope, "d_corr_slope_r2" => fit.r2,
                          "d_corr_slope_r_lo" => fit.r_lo, "d_corr_slope_r_hi" => fit.r_hi,
                          "d_corr_slope_n" => float(fit.n_points))
            push!(out, merge(NamedTuple(template), (quantity = name, value = v)))
        end
    end

    @printf("fitted %d of %d cells (%.1f%%); the rest had no usable window\n",
            n_fit_ok, length(cells), 100 * n_fit_ok / length(cells))
    good = out[(out.quantity .== "d_corr_slope") .& isfinite.(out.value), :value]
    r2s  = out[(out.quantity .== "d_corr_slope_r2") .& isfinite.(out.value), :value]
    @printf("slope: median %.3f  range %.3f .. %.3f      r2: median %.4f  min %.4f\n",
            median(good), minimum(good), maximum(good), median(r2s), minimum(r2s))

    @label write_out
    CSV.write(vpath, vcat(df, out, out_pr))
    man["backfilled_corr_dim_slope"] = Dict(
        "when" => string(Dates.now()), "theiler" => THEILER, "n_r" => N_R,
        "note" => "derived from the stored c_int_*/r_min/r_max by corr_dim_slope; " *
                  "no trajectory was re-read")
    open(joinpath(setdir, "manifest.json"), "w") do io; JSON.print(io, man, 2); end
    println("wrote ", vpath)
end

using Dates
main()
