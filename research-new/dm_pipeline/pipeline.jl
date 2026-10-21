# pipeline.jl — the D(M) pipeline core: g* estimation, network build, simulation, subsampling,
# metrics, aggregation and output writing.
#
# One run = one condition (alpha, g_ratio) = many network realizations.
# Each realization is simulated ONCE at full N; every M on the grid is then obtained by
# subsampling rows of that single trajectory (never re-simulating).

using LinearAlgebra, Statistics, Random, Dates
using DataFrames, CSV, JSON
using HeavyRNN

# =====================================================================================
# g* — per-realization critical gain
# =====================================================================================

"""
    estimate_g_star(cfg, rnn) -> (g_star, info::Dict)

Estimate the critical gain of **this particular realization**. `rnn` must hold the unit-scale
draw W₀ (i.e. be constructed with `g = 1.0`); `g = g_ratio * g_star` is applied afterwards.

- `:eigen` — first crossing of the unit circle. `g* = 1 / ρ(W₀)` with `ρ = max|eigvals(W₀)|`,
  so that at `g = g*` the Jacobian at `x = 0` has spectral radius exactly 1. One `eigvals`, O(N³).
- `:mle` — first zero crossing of the largest Lyapunov exponent, found by bisection on the gain.
  Each evaluation is a full Lyapunov run, so this path is substantially more expensive.

The returned `info` is recorded per realization in the output.
"""
function estimate_g_star(cfg::DMConfig, rnn)
    if cfg.g_star_method === :eigen
        rho = maximum(abs, eigvals(Matrix(rnn.W)))
        rho > 0 || throw(ErrorException("spectral radius of W₀ is 0 — cannot define g*"))
        return 1 / rho, Dict{String,Any}("rho_W0" => rho)

    elseif cfg.g_star_method === :mle
        lo, hi = cfg.g_star_mle_bracket
        f_lo = _mle_at_gain(cfg, rnn, lo)
        f_hi = _mle_at_gain(cfg, rnn, hi)
        if f_lo > 0 || f_hi < 0
            throw(ErrorException(
                "MLE bracket ($lo, $hi) does not bracket a zero crossing " *
                "(MLE(lo)=$(round(f_lo; digits=4)), MLE(hi)=$(round(f_hi; digits=4))); " *
                "widen g_star_mle_bracket"))
        end
        iters = 0
        while (hi - lo) > cfg.g_star_mle_tol && iters < cfg.g_star_mle_maxiter
            mid = (lo + hi) / 2
            if _mle_at_gain(cfg, rnn, mid) < 0
                lo = mid
            else
                hi = mid
            end
            iters += 1
        end
        g_star = (lo + hi) / 2
        return g_star, Dict{String,Any}("mle_iters" => iters, "mle_bracket_final" => [lo, hi])
    end
    throw(ArgumentError("unknown g_star_method :$(cfg.g_star_method)"))
end

# Largest Lyapunov exponent of this W₀ rescaled to gain `g`. set_gain! rescales in place
# (no redraw), so every evaluation uses the same realization.
function _mle_at_gain(cfg::DMConfig, rnn, g::Float64)
    set_gain!(rnn, g)
    reset_state!(rnn)
    rnn.state .= cfg.state_init_scale .* randn(length(rnn.state))
    return compute_mle(rnn, cfg.g_star_mle_T, cfg.g_star_mle_warmup, Quenched())
end

# =====================================================================================
# One realization: build network, estimate g*, simulate
# =====================================================================================

"""
    simulate_realization(cfg, seed) -> (trajectory, meta::Dict)

Draw one network (seeded), estimate its g*, set `g = g_ratio * g*`, and simulate once at full N.
Returns the recorded `N × T_rec` trajectory plus the realization metadata.
"""
function simulate_realization(cfg::DMConfig, seed::Integer)
    Random.seed!(seed)

    sampler = make_symmetric_stable_sampler(cfg.alpha)
    rnn = RNN(cfg.N, 1.0, sampler, tanh)        # W = W₀ at unit scale

    g_star, gs_info = estimate_g_star(cfg, rnn)
    g_actual = cfg.g_ratio * g_star
    set_gain!(rnn, g_actual)                     # rescale the SAME W₀, no redraw

    reset_state!(rnn)
    rnn.state .= cfg.state_init_scale .* randn(cfg.N)   # escape the x = 0 fixed point

    T_rec = cfg.T_total - cfg.warmup_T
    trajectory, rec = cfg.record_stride == 1 ?
        create_full_trajectory_recorder(rnn.state, T_rec) :
        create_strided_trajectory_recorder(rnn.state, T_rec, cfg.record_stride)

    inputs = cfg.input_std > 0 ? make_white_noise_input(cfg.N, cfg.input_std) : nothing

    run_simulation!(rnn, cfg.T_total, Quenched();
                    warmup_T = cfg.warmup_T, recorder = rec, inputs = inputs)

    traj = Matrix{Float64}(trajectory)           # SVCA requires a concrete Float64 matrix

    # Realization-level collapse check (same criterion the metrics use)
    mean_var = mean(vec(var(traj; dims = 2)))
    meta = Dict{String,Any}(
        "seed"          => seed,
        "g_star"        => g_star,
        "g_star_method" => String(cfg.g_star_method),
        "g_actual"      => g_actual,
        "mean_variance" => mean_var,
        "collapsed"     => mean_var < cfg.pr_var_tol,
    )
    merge!(meta, gs_info)
    return traj, meta
end

# =====================================================================================
# Metrics on one (sub)trajectory
# =====================================================================================

"""
    compute_metrics(X, cfg, rng) -> Dict{Symbol,Any}

Compute the requested subset of the three metrics on an `M × T` matrix.
`:svca_slope` and `:svca_n90` share a single SVCA spectrum.
"""
function compute_metrics(X::Matrix{Float64}, cfg::DMConfig, rng::AbstractRNG)
    out = Dict{Symbol,Any}()

    if :pr_cov in cfg.metrics
        r = compute_participation_ratio(X; kind = :cov, var_tol = cfg.pr_var_tol)
        out[:pr_cov]           = r.collapsed ? NaN : r.pr
        out[:pr_cov_collapsed] = r.collapsed
    end

    want_slope = :svca_slope in cfg.metrics
    want_n90   = :svca_n90   in cfg.metrics
    if want_slope || want_n90
        R = compute_svca_spectrum(X; n_split_rounds = cfg.svca_n_split_rounds,
                                     block_len = cfg.svca_block_len, rng = rng)
        if want_slope
            f = svca_log_log_fit(R; k_min = cfg.svca_k_min, k_max = cfg.svca_k_max,
                                    min_n_points = cfg.svca_min_n_points)
            out[:svca_slope]    = f.slope
            out[:svca_r2]       = f.r2
            out[:svca_n_points] = f.n_points
            out[:svca_k_min]    = f.k_min
            out[:svca_k_max]    = f.k_max
        end
        if want_n90
            ev = svca_explained_var(R; threshold = cfg.svca_explained_threshold,
                                       svar_tol = cfg.svca_svar_tol)
            out[:svca_n90]           = ev.collapsed ? NaN : Float64(ev.n)
            out[:svca_n90_collapsed] = ev.collapsed
        end
    end
    return out
end

# =====================================================================================
# Subsampling + per-realization rows
# =====================================================================================

# Reproducible, independent RNG for a given (realization, M, repeat) — unlike the archived
# pipeline, whose subsample draws used the unseeded global RNG and were never saved.
_sub_rng(seed, M, rep) = Xoshiro(hash((seed, M, rep)))

_finite(xs) = [x for x in xs if x isa Real && isfinite(x)]
_nanmean(xs) = (v = _finite(xs); isempty(v) ? NaN : mean(v))
_nanstd(xs)  = (v = _finite(xs); length(v) < 2 ? NaN : std(v))

"""
    realization_rows(traj, meta, cfg, r) -> (rows, indices)

For one realization: for every M on the grid, draw `n_subsamples` random neuron subsets, compute
the metrics on each, and average over the repeats — producing one row per `(realization, M)`.
"""
function realization_rows(traj::Matrix{Float64}, meta::Dict, cfg::DMConfig, r::Int)
    seed = meta["seed"]
    rows = NamedTuple[]
    indices = Dict{String,Any}()

    for M in m_grid(cfg)
        per_sub = Dict{Symbol,Any}[]
        for s in 1:cfg.n_subsamples
            rng = _sub_rng(seed, M, s)
            idx = randperm(rng, cfg.N)[1:M]
            cfg.save_subsample_indices && (indices["M$(M)_rep$(s)"] = idx)
            X = Matrix{Float64}(traj[idx, :])
            push!(per_sub, compute_metrics(X, cfg, _sub_rng(seed, M, s + 10_000)))
        end

        get_vals(key) = [get(d, key, NaN) for d in per_sub]
        count_flag(key) = count(d -> get(d, key, false) === true, per_sub)

        push!(rows, (
            realization    = r,
            seed           = seed,
            g_star         = meta["g_star"],
            g_star_method  = meta["g_star_method"],
            g_actual       = meta["g_actual"],
            traj_collapsed = meta["collapsed"],
            M              = M,
            n_subsamples   = cfg.n_subsamples,

            pr_cov_mean         = _nanmean(get_vals(:pr_cov)),
            pr_cov_std          = _nanstd(get_vals(:pr_cov)),
            pr_cov_n_collapsed  = count_flag(:pr_cov_collapsed),

            svca_slope_mean     = _nanmean(get_vals(:svca_slope)),
            svca_slope_std      = _nanstd(get_vals(:svca_slope)),
            svca_r2_mean        = _nanmean(get_vals(:svca_r2)),
            svca_n_points_mean  = _nanmean(get_vals(:svca_n_points)),
            svca_k_min          = get(per_sub[1], :svca_k_min, missing),
            svca_k_max          = get(per_sub[1], :svca_k_max, missing),

            svca_n90_mean       = _nanmean(get_vals(:svca_n90)),
            svca_n90_std        = _nanstd(get_vals(:svca_n90)),
            svca_n90_n_collapsed = count_flag(:svca_n90_collapsed),
        ))
    end
    return rows, indices
end

# =====================================================================================
# Aggregation across realizations — this is the D(M) answer
# =====================================================================================

"""
    summarize(realizations::DataFrame, cfg) -> DataFrame

Mean ± std ACROSS realizations for every metric, one row per M (the x-axis / y-axis table).
Collapsed realizations are counted and, when `drop_collapsed`, excluded from the means.
"""
function summarize(realizations::DataFrame, cfg::DMConfig)
    metric_cols = [:pr_cov_mean, :svca_slope_mean, :svca_r2_mean, :svca_n90_mean]
    out = DataFrame()

    for M in sort(unique(realizations.M))
        sub = realizations[realizations.M .== M, :]
        kept = cfg.drop_collapsed ? sub[.!sub.traj_collapsed, :] : sub

        row = Dict{Symbol,Any}(
            :M                     => M,
            :n_realizations        => nrow(sub),
            :n_realizations_valid  => nrow(kept),
            :n_collapsed           => count(sub.traj_collapsed),
        )
        for c in metric_cols
            vals = nrow(kept) == 0 ? Float64[] : collect(skipmissing(kept[!, c]))
            base = replace(String(c), "_mean" => "")
            row[Symbol(base, "_mean")] = _nanmean(vals)
            row[Symbol(base, "_std")]  = _nanstd(vals)
            row[Symbol(base, "_n")]    = length(_finite(vals))
        end
        append!(out, DataFrame(row))
    end
    return out
end

# =====================================================================================
# Output
# =====================================================================================

function _provenance()
    git(args...) = try
        readchomp(Cmd(`git $(collect(args))`; dir = dirname(@__DIR__)))
    catch
        "unknown"
    end
    return Dict{String,Any}(
        "git_sha"       => git("rev-parse", "HEAD"),
        "git_branch"    => git("rev-parse", "--abbrev-ref", "HEAD"),
        "julia_version" => string(VERSION),
        "hostname"      => gethostname(),
        "nthreads"      => Threads.nthreads(),
        "started_at"    => string(now()),
    )
end

"""
    run_condition(cfg) -> NamedTuple

Execute one condition end to end and write all artifacts. Returns
`(; outdir, summary, realizations, config)`.
"""
function run_condition(cfg::DMConfig)
    validate(cfg)
    ms = m_grid(cfg)

    outdir = joinpath(cfg.output_root, run_name(cfg))
    mkpath(outdir)

    # Write the config BEFORE computing, so even a crashed run leaves full provenance.
    prov = _provenance()
    open(joinpath(outdir, "config.json"), "w") do io
        JSON.print(io, Dict("config" => to_dict(cfg),
                            "provenance" => prov,
                            "M_grid" => ms), 2)
    end

    # Pre-generate every realization seed before any seeding happens.
    seed_rng = Xoshiro(cfg.master_seed)
    seeds = rand(seed_rng, 1:typemax(Int32), cfg.n_realizations)

    all_rows = Vector{Vector{NamedTuple}}(undef, cfg.n_realizations)
    status   = Vector{Dict{String,Any}}(undef, cfg.n_realizations)
    all_idx  = Dict{String,Any}()
    lk = ReentrantLock()
    csv_path = joinpath(outdir, "realizations.csv")

    Threads.@threads for r in 1:cfg.n_realizations
        t0 = time()
        try
            traj, meta = simulate_realization(cfg, seeds[r])
            rows, idx = realization_rows(traj, meta, cfg, r)
            all_rows[r] = rows
            status[r] = Dict{String,Any}("realization" => r, "status" => "done",
                                         "elapsed_s" => time() - t0, "meta" => meta)
            lock(lk) do
                df = DataFrame(rows)
                CSV.write(csv_path, df; append = isfile(csv_path))
                cfg.save_subsample_indices && merge!(all_idx, Dict("r$(r)" => idx))
                if cfg.save_trajectories
                    mkpath(joinpath(outdir, "trajectories"))
                    CSV.write(joinpath(outdir, "trajectories", "r$(r).csv"),
                              DataFrame(traj, :auto))
                end
            end
        catch e
            all_rows[r] = NamedTuple[]
            status[r] = Dict{String,Any}("realization" => r, "status" => "failed",
                                         "elapsed_s" => time() - t0,
                                         "error" => sprint(showerror, e))
            @warn "realization $r failed" exception = e
        end
    end

    realizations = DataFrame(reduce(vcat, all_rows; init = NamedTuple[]))
    summary = nrow(realizations) == 0 ? DataFrame() : summarize(realizations, cfg)
    nrow(summary) > 0 && CSV.write(joinpath(outdir, "summary.csv"), summary)

    open(joinpath(outdir, "manifest.json"), "w") do io
        JSON.print(io, Dict("provenance" => prov,
                            "finished_at" => string(now()),
                            "n_realizations" => cfg.n_realizations,
                            "n_failed" => count(s -> s["status"] == "failed", status),
                            "M_grid" => ms,
                            "realizations" => status), 2)
    end
    if cfg.save_subsample_indices && !isempty(all_idx)
        open(joinpath(outdir, "subsample_indices.json"), "w") do io
            JSON.print(io, all_idx, 2)
        end
    end

    return (; outdir, summary, realizations, config = cfg)
end

"""
    run_condition(; kwargs...) -> NamedTuple

Convenience entry: build a `DMConfig` from the constants plus any overrides, then run it.

    run_condition(alpha = 1.75, g_ratio = 1.0, N = 2000)
"""
run_condition(; kwargs...) = run_condition(DMConfig(; kwargs...))
