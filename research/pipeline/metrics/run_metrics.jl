#!/usr/bin/env julia
# Compute metrics over recorded trajectories.
#
#   julia --project=. -t 18 research/pipeline/metrics/run_metrics.jl \
#       --dataset q1auto_20261125T120803 \
#       --metrics pr_cov,pr_pear,pr_split_block_cov,svca \
#       --m-grid 8,16,32,64,128,256,512,1024,2000 --repeats 10 \
#       --out metrics/q1auto_a2_v1
#
#   julia --project=. research/pipeline/metrics/run_metrics.jl --list          # what is registered
#   julia --project=. research/pipeline/metrics/run_metrics.jl --dataset D --metrics mpe --dry-run
#
# Resumable: re-running skips every (rec_id, metric, M, repeat) already in values.csv, so
# an interrupted pass continues, and ADDING A METRIC recomputes only the new one.
#
# This file is the generalization of q1_dimensionality/*/src/subsets.jl, which does the
# same three things -- permute rows once per repeat, take nested prefixes, apply the
# metrics -- but hardcoded into one study, for one metric set, over trajectories that were
# thrown away afterwards.

using HeavyRNN, ArgParse, CSV, DataFrames, JSON, Random, Dates, Printf
using Base.Threads: @threads, nthreads, Atomic, atomic_add!

include(joinpath(@__DIR__, "registry.jl"))

const OUT_COLUMNS = [:rec_id, :dataset, :alpha, :realization, :gain_index, :g, :label,
                     :drive, :M, :repeat, :metric, :quantity, :value]

function parse_args_()
    s = ArgParseSettings(description = "Compute metrics over recorded trajectories.")
    @add_arg_table! s begin
        "--dataset";  arg_type = String; default = nothing; help = "dataset name in data/"
        "--alphas";   arg_type = String; default = nothing; help = "comma-separated filter"
        "--family";   arg_type = String; default = nothing; help = "comma-separated family filter (levy, lognormal, gauss_plus_spatial, ...)"
        "--drive";    arg_type = String; default = nothing; help = "autonomous | driven"
        "--metrics";  arg_type = String; default = nothing; help = "comma-separated metric names"
        "--m-grid";   arg_type = String; default = nothing; help = "comma-separated M; default: full N"
        "--repeats";  arg_type = Int;    default = 1;       help = "row permutations per recording"
        "--out";      arg_type = String; default = nothing; help = "output directory"
        "--seed";     arg_type = Int;    default = 20261130; help = "seeds the row permutations"
        "--params";   arg_type = String; default = nothing
            help = "override metric params, e.g. pr_split_block_cov:gap=20,n_pairs=2;svca:k_max=16"
        "--data-root"; arg_type = String; default = nothing
            help = "read recordings from somewhere other than data/"
        "--labels";   arg_type = String; default = nothing; help = "comma-separated gain-rung labels, e.g. 'eig x 0.7,eig x 0.85'"
        "--rescale";  action = :store_true; help = "trim the dead tail and normalize X before any metric (see RESCALE below)"
        "--list";     action = :store_true; help = "print the registry and exit"
        "--dry-run";  action = :store_true; help = "print what would be computed, then exit"
    end
    return parse_args(s)
end

parse_ints(s) = parse.(Int, strip.(split(s, ",")))

"""
    parse_overrides("metric:key=val,key=val;metric2:key=val") -> Dict{Symbol,NamedTuple}

Lets a metric set reproduce a study's exact settings. Params are part of a metric's
identity, not incidental: pr_split_block with gap = 20 and with gap = 100 are different
measurements, and a table that mixed them without saying so would be wrong in a way no
one could see. Whatever is passed here is recorded in manifest.json.
"""
function parse_overrides(s)
    out = Dict{Symbol,NamedTuple}()
    s === nothing && return out
    for part in split(s, ";")
        isempty(strip(part)) && continue
        mname, kvs = split(part, ":", limit = 2)
        pairs_ = Pair{Symbol,Any}[]
        for kv in split(kvs, ",")
            k, v = split(kv, "=", limit = 2)
            parsed = something(tryparse(Int, v), tryparse(Float64, v),
                               startswith(v, ":") ? Symbol(v[2:end]) : v)
            push!(pairs_, Symbol(strip(k)) => parsed)
        end
        out[Symbol(strip(mname))] = NamedTuple(pairs_)
    end
    return out
end
parse_floats(s) = parse.(Float64, strip.(split(s, ",")))

function print_registry()
    println("Registered metrics (", length(REGISTRY), "):\n")
    for name in sort(collect(keys(REGISTRY)))
        m = REGISTRY[name]
        @printf("  %-22s  %s\n", name, m.requires)
        for line in split(m.doc, "\n")
            println("      ", line)
        end
        isempty(pairs(m.params)) || println("      params: ", m.params)
        println()
    end
    println("Tier :network metrics (the Lyapunov family) are NOT registered -- they need W")
    println("and the tangent dynamics, so a stored trajectory cannot produce them.")
end

"""
Nested row subsets as contiguous prefixes of one permutation per repeat.

One permutation, then `@view Xp[1:M, :]` for every M, so the subsets are NESTED: the
M = 16 sample is the M = 8 sample plus 8 more neurons, which is what makes D(M) a curve
for one population rather than a comparison of unrelated draws. Copying into Xp once per
repeat costs one pass; materialising a fresh X[idx, :] per (M, repeat) would not.
"""
function fill_permuted!(Xp::AbstractMatrix, X::AbstractMatrix, rng::AbstractRNG)
    perm = randperm(rng, size(X, 1))
    @inbounds for (k, i) in enumerate(perm)
        @views Xp[k, :] .= X[i, :]
    end
    return Xp
end

function main()
    a = parse_args_()
    if a["list"]
        print_registry(); return
    end
    a["metrics"] === nothing && error("--metrics is required (see --list)")
    names = Symbol.(strip.(split(a["metrics"], ",")))
    ms = [metric(n) for n in names]
    for m in ms
        m.requires === :trajectory || error(
            "$(m.name) requires $(m.requires): it needs W and the tangent dynamics, which " *
            "a recorded trajectory does not contain. See the note at the bottom of registry.jl.")
    end

    a["data-root"] === nothing || set_data_root!(a["data-root"])
    overrides = parse_overrides(a["params"])
    for k in keys(overrides)
        k in names || error("--params names $k, which is not in --metrics")
    end

    sel = Dict{Symbol,Any}()
    a["dataset"] === nothing || (sel[:dataset] = a["dataset"])
    a["drive"]   === nothing || (sel[:drive]   = drive_token(a["drive"]))
    a["alphas"]  === nothing || (sel[:alpha]   = parse_floats(a["alphas"]))
    a["family"]  === nothing || (sel[:family]  = String.(strip.(split(a["family"], ","))))
    recs = select_recordings(; sel...)
    # rung filter: `label` is not a select_recordings key (it is a string, and the keys are
    # the physical coordinates), so it is applied after.
    if a["labels"] !== nothing
        want = String.(strip.(split(a["labels"], ",")))
        recs = recs[in.(String.(recs.label), Ref(want)), :]
        nrow(recs) == 0 && error("no recordings carry any of the labels $want")
    end
    nrow(recs) == 0 && error("no recordings match $(sel). Is results/<corpus>/data/index.csv populated?")

    outdir = a["out"] === nothing ?
             joinpath(abspath(joinpath(@__DIR__, "..")),
                      "run_" * Dates.format(now(), "yyyymmddTHHMMSS")) : abspath(a["out"])
    values_path = joinpath(outdir, "values.csv")

    mgrid = a["m-grid"] === nothing ? Int[] : parse_ints(a["m-grid"])
    reps  = a["repeats"]

    println("recordings : ", nrow(recs))
    println("metrics    : ", join(names, ", "))
    println("M grid     : ", isempty(mgrid) ? "full N only" : join(mgrid, ", "))
    println("repeats    : ", reps, isempty(mgrid) ? "  (ignored: no M grid)" : "")
    println("out        : ", outdir)
    println("threads    : ", nthreads())
    if a["dry-run"]
        n = nrow(recs) * length(ms) * max(1, length(mgrid)) * (isempty(mgrid) ? 1 : reps)
        println("\n--dry-run: would compute ", n, " (recording, metric, M, repeat) cells.")
        return
    end

    mkpath(outdir)
    # Resume: a cell already present is never recomputed. Keyed on the four things that
    # identify it, so adding a metric to an existing output directory computes only that one.
    done = Set{Tuple{String,String,Int,Int}}()
    if isfile(values_path)
        old = CSV.read(values_path, DataFrame)
        for r in eachrow(old)
            push!(done, (String(r.rec_id), String(r.metric), Int(r.M), Int(r.repeat)))
        end
        println("resume     : ", length(done), " cells already done")
    end

    open(joinpath(outdir, "manifest.json"), "w") do io
        JSON.print(io, Dict(
            "created" => string(now()),
            "selection" => Dict(string(k) => v for (k, v) in sel),
            "n_recordings" => nrow(recs),
            "metrics" => Dict(string(m.name) => Dict(
                "requires" => string(m.requires),
                "params" => Dict(string(k) => string(v)
                                 for (k, v) in pairs(merge(m.params, get(overrides, m.name, (;))))),
                "doc" => m.doc) for m in ms),
            "m_grid" => mgrid, "repeats" => reps, "seed" => a["seed"],
            "julia" => string(VERSION), "threads" => nthreads(),
            "git_sha" => (try strip(read(`git -C $(@__DIR__) rev-parse HEAD`, String)) catch; "" end),
        ), 2)
    end

    lk = ReentrantLock()
    ndone = Atomic{Int}(0)
    t0 = time()
    rowlist = collect(eachrow(recs))

    @threads for ri in eachindex(rowlist)
        rec = rowlist[ri]
        local X
        try
            X = read_recording(rec).X
        catch e
            @warn "could not read recording" rec_id = rec.rec_id exception = e
            continue
        end
        # RESCALE. Below g*_eig an autonomous state decays geometrically, so after 17000
        # steps it is 1e-45 (and at eig x 0.7, 1e-310 -- denormal). Every metric here is
        # scale-free in principle, but the arithmetic is not: tr(C)^2 underflows to 0 long
        # before the shape is lost, and the var_tol collapse guard is an ABSOLUTE threshold
        # in activity units, so it rejects a perfectly well-conditioned shape for being
        # small. Dividing by the rms removes both problems and changes nothing for a live
        # recording. `x_rms` is recorded so the absolute scale is never lost.
        #
        # It is not free for every metric: anything with an absolute scale (the entropy
        # family's binning) measures the NORMALIZED state under this flag, which is a
        # different quantity from the unnormalized one. That is why it is opt-in rather
        # than always on -- the existing tables were computed without it.
        x_rms = sqrt(mean(abs2, X))
        # Time samples that have not underflowed to exactly zero. The decay is monotone, so
        # these are a PREFIX (checked: no recording has a live sample after its first dead
        # one), and the dead tail is not data -- it is thousands of identical points at the
        # origin. Leaving it in does not merely dilute the answer: it puts the minimum
        # pairwise distance at exactly 0, which is what collapsed every corr_dim cell below
        # g*_eig while pr_cov returned a number. Trimming is therefore part of handling a
        # decayed recording, not a separate convenience.
        n_alive = count(j -> any(!iszero, view(X, :, j)), axes(X, 2))
        if a["rescale"]
            n_alive >= 2 && n_alive < size(X, 2) && (X = X[:, 1:n_alive])
            isfinite(x_rms) && x_rms > 0 && (X = X ./ x_rms)
            # after trimming, the surviving block has its own scale; rescale on THAT, or a
            # 17%-alive recording is still divided by an rms the dead tail dragged to zero
            blk = sqrt(mean(abs2, X))
            isfinite(blk) && blk > 0 && (X = X ./ blk)
        end

        N = size(X, 1)
        Ms = isempty(mgrid) ? [N] : filter(<=(N), mgrid)
        nrep = isempty(mgrid) ? 1 : reps
        Xp = isempty(mgrid) ? X : Matrix{Float64}(undef, N, size(X, 2))

        out = NamedTuple[]
        # two per-recording diagnostics, under a pseudo-metric so they carry the same
        # columns and the same resume key as everything else
        if !((String(rec.rec_id), "recording", 0, 0) in done)
            for (q, v) in ("x_rms" => x_rms, "n_alive" => float(n_alive))
                push!(out, (rec_id = String(rec.rec_id), dataset = String(rec.dataset),
                            alpha = rec.alpha, realization = rec.realization,
                            gain_index = rec.gain_index, g = rec.g,
                            label = rec.label, drive = rec.drive,
                            M = 0, repeat = 0, metric = "recording",
                            quantity = q, value = v))
            end
        end
        for rep in 1:nrep
            if !isempty(mgrid)
                # Keyed on the recording, so the same recording gives the same subsets in
                # every run and in every metric set -- two metrics at M = 64 see the SAME
                # 64 neurons, which is what makes them comparable at all.
                rng = MersenneTwister(hash((String(rec.rec_id), rep, a["seed"])) % typemax(Int32))
                fill_permuted!(Xp, X, rng)
            end
            for M in Ms
                Xm = isempty(mgrid) ? X : @view Xp[1:M, :]
                for m in ms
                    (String(rec.rec_id), String(m.name), M, rep) in done && continue
                    local res
                    try
                        res = m.fn(Xm, merge(m.params, get(overrides, m.name, (;))),
                                   (rec_id = String(rec.rec_id), M = M, repeat = rep))
                    catch e
                        @warn "metric failed" rec_id = rec.rec_id metric = m.name M = M exception = e
                        continue
                    end
                    for (q, v) in flatten_result(res)
                        push!(out, (rec_id = String(rec.rec_id), dataset = String(rec.dataset),
                                    alpha = rec.alpha, realization = rec.realization,
                                    gain_index = rec.gain_index, g = rec.g,
                                    label = rec.label, drive = rec.drive,
                                    M = M, repeat = rep, metric = String(m.name),
                                    quantity = q, value = v))
                    end
                end
            end
        end
        if !isempty(out)
            df = DataFrame(out)[!, OUT_COLUMNS]
            lock(lk) do
                CSV.write(values_path, df; append = isfile(values_path))
            end
        end
        n = atomic_add!(ndone, 1) + 1
        n % 10 == 0 && @info "progress" done = "$n/$(length(rowlist))" elapsed_min = round((time()-t0)/60, digits=1)
    end

    println("\nwrote ", values_path)
    println("elapsed ", round((time() - t0) / 60, digits = 1), " min")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
