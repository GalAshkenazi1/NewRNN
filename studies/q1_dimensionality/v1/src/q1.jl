# q1.jl — Q1: dimensionality versus how much of the network you observe, D(M).
#
# For each network we drive it with fixed-sigma white noise at a ladder of gains, record a
# strided trajectory, and measure three dimensionality metrics on nested random subsets of M
# neurons: the participation ratio, the number of SVCA components carrying 90% of the reliable
# shared variance, and the SVCA log-log slope.
#
# The gain ladder is the point of the design. It is anchored on the MEASURED critical gains from
# the completed Q2 sweep rather than on theory: because this study reuses Q2's master_seed and
# N, every realization's own g*_eig and g*_MLE are already known, and the ladder is placed to
# bracket both landmarks and to sample the window between them -- where the slow transition to
# low-dimensional chaos lives.
#
# Nothing but metric rows is written. All 90 (M, repeat) evaluations for a unit happen while its
# trajectory is still in RAM.

using LinearAlgebra, Statistics, Random, Dates
using DataFrames, CSV, JSON, NPZ
using HeavyRNN

# Q2 supplies unit_seed, spectral_radius, bootstrap_ci and the robust summary helpers.
include(joinpath(@__DIR__, "..", "..", "..", "q2_critical_gain", "v2", "src", "q2.jl"))
include(joinpath(@__DIR__, "subsets.jl"))

# results/ is split in two, and every writer must pick the right half:
#   results/sweeps/  one directory per simulated sweep  (written by run_sweep)
#   results/conj/    conjoined/aggregated datasets built from >= 2 sweeps (written by
#                    src/combine_runs.py). Nothing here is simulated directly.
# Keeping them apart means "which of these are raw runs?" is answered by the path, not by
# remembering which tag meant what.
const Q1_RESULTS_ROOT = abspath(joinpath(@__DIR__, "..", "results"))
const Q1_OUTPUT_ROOT  = joinpath(Q1_RESULTS_ROOT, "sweeps")
const Q1_CONJ_ROOT    = joinpath(Q1_RESULTS_ROOT, "conj")

# The completed 150-realization Q2 Mode B sweep: 1350 units, zero failures. Its units.csv is the
# lookup table for per-realization g*_eig and g*_MLE.
const DEFAULT_Q2_RUN = abspath(joinpath(@__DIR__, "..", "..", "..", "q2_critical_gain", "v2",
                                        "results", "q2v2_mle_20261102T120953"))

# MUST match the seed the Q2 run was launched with (its own DEFAULT_MASTER_SEED is different).
const Q2_RUN_MASTER_SEED = 20_261_102

"""
    Q1Config(; kwargs...)

Configuration for a Q1 D(M) sweep. Defaults are the initial demo grid.
"""
Base.@kwdef struct Q1Config
    alphas::Vector{Float64} = [1.0, 1.5, 1.9, 2.0]
    N::Int                  = 2000
    n_realizations::Int     = 8

    # --- gain ladder, in units of the realization's own measured landmarks ---
    ordered_factors::Vector{Float64} = [0.70, 0.85, 0.95]   # x g*_eig
    # Window sampling is deliberately dense at the LOW end. The pilot found that PR collapses from
    # ~127 to ~2.5 between u = 0 and u = 0.25 at alpha >= 1.9 -- the whole dimensionality collapse
    # happens in the first quarter of the window, so uniform spacing would step right over it.
    window_us::Vector{Float64}       = [0.05, 0.10, 0.25, 0.50, 0.75]
    chaotic_factors::Vector{Float64} = [1.05, 1.15, 1.35, 1.70]  # x g*_MLE

    # --- subsets ---
    m_values::Vector{Int} = [8, 16, 32, 64, 128, 256, 512, 1024, 2000]
    n_repeats::Int        = 10    # index permutations per realization; subsets nest within each

    # --- drive ---
    sigma::Float64 = 0.01   # fixed. Large enough to excite the subcritical regime, small enough
                            # to keep tanh near-linear so the measurement reflects W, not saturation.

    # --- simulation / sampling ---
    warmup_T::Int  = 2000
    # stride = 1. The pilot measured the integrated autocorrelation time as ~1 almost everywhere
    # (the drive is white and the map has no leak), and more decisively: PR is unchanged to three
    # significant figures when the trajectory is thinned from T = 20000 to T = 1000. Sampling is
    # therefore not the binding constraint, and striding would only throw away data. One genuinely
    # slow unit exists (alpha=1.5 r=2 at g*_MLE, autocorrelation ~0.8 out to lag 50) but its PR is
    # stride-insensitive too.
    stride::Int    = 1
    # 10_000, not more: PR is unchanged to 3 s.f. down to T = 1000, so extra samples buy nothing
    # for the metrics while costing linearly in both simulation and the M^2*T covariance GEMMs.
    # The binding constraint is instead the split-block half-block size h = (n_record/n_pairs -
    # gap)/2, which should exceed M_max or the estimator's VARIANCE blows up at the largest subset:
    # 10_000 with n_pairs = 2 gives h = 2450 > M_max = 2000.
    n_record::Int  = 10_000  # recorded samples per unit
    tau_n_probe::Int = 64    # neurons sampled for the estimate_T_eff diagnostic (it is O(N*lags))

    # --- metrics ---
    pr_kinds::Vector{Symbol} = [:cov, :pear]   # :cov is primary
    pr_n_pairs::Int = 2
    pr_gap::Int     = 100    # in RECORDED samples; already strided, so this is many tau
    svca_block_len::Int        = 50
    svca_n_split_rounds::Int   = 1
    svca_threshold::Float64    = 0.90
    slope_k_max::Int           = 32   # FIXED across M (SVCA-4): a free k_max makes the slope
                                      # drift with M even when the PR is flat.
    m_floor_explained::Int = 32
    m_floor_slope::Int     = 64

    # --- reproducibility / output ---
    master_seed::Int    = Q2_RUN_MASTER_SEED
    q2_run_dir::String  = DEFAULT_Q2_RUN
    output_root::String = Q1_OUTPUT_ROOT
    save_trajectories::Bool = false
    n_boot::Int = 2000
    # The Q2 landmarks are only meaningful at the N they were measured at: for alpha < 2,
    # rho(W0) grows with N (heavy-tailed extremes), so g*_eig is strongly N-dependent. Using them
    # at another N is silently wrong, not approximately right. Only the smoke test overrides this.
    allow_n_mismatch::Bool = false
end

total_T(cfg::Q1Config) = cfg.warmup_T + cfg.stride * cfg.n_record
n_gains(cfg::Q1Config)  = length(cfg.ordered_factors) + 1 + length(cfg.window_us) + 1 +
                          length(cfg.chaotic_factors)

to_dict(cfg::Q1Config) =
    Dict{String,Any}(String(f) => getfield(cfg, f) for f in fieldnames(Q1Config))

function validate(cfg::Q1Config)
    cfg.N > 1 || throw(ArgumentError("N must be > 1"))
    all(a -> 0 < a <= 2, cfg.alphas) || throw(ArgumentError("alphas must lie in (0, 2]"))
    cfg.n_realizations >= 1 || throw(ArgumentError("n_realizations must be >= 1"))
    cfg.n_repeats >= 1 || throw(ArgumentError("n_repeats must be >= 1"))
    isempty(cfg.m_values) && throw(ArgumentError("m_values must not be empty"))
    all(m -> 1 <= m <= cfg.N, cfg.m_values) ||
        throw(ArgumentError("every M must satisfy 1 <= M <= N=$(cfg.N)"))
    issorted(cfg.m_values) || throw(ArgumentError("m_values must be sorted ascending"))
    cfg.stride >= 1 || throw(ArgumentError("stride must be >= 1"))
    cfg.n_record >= 100 || throw(ArgumentError("n_record must be >= 100"))
    cfg.sigma > 0 || throw(ArgumentError("sigma must be > 0"))
    all(k -> k in (:cov, :pear), cfg.pr_kinds) ||
        throw(ArgumentError("pr_kinds must be :cov and/or :pear"))
    # compute_pr_split_block needs each half-block to have >= 2 samples.
    h = div(div(cfg.n_record, cfg.pr_n_pairs) - cfg.pr_gap, 2)
    h >= 2 || throw(ArgumentError("n_record/pr_n_pairs/pr_gap leave h=$h < 2"))
    2 * cfg.slope_k_max <= cfg.m_floor_slope ||
        throw(ArgumentError("m_floor_slope=$(cfg.m_floor_slope) < 2*slope_k_max=$(2*cfg.slope_k_max): " *
                            "the fixed fit range would not fit in the smallest subset"))
    cfg.m_floor_explained <= cfg.m_floor_slope ||
        throw(ArgumentError("m_floor_explained must be <= m_floor_slope"))
    isdir(cfg.q2_run_dir) || throw(ArgumentError("Q2 run dir not found: $(cfg.q2_run_dir)"))
    q2cfg_path = joinpath(cfg.q2_run_dir, "config.json")
    if isfile(q2cfg_path)
        q2 = JSON.parsefile(q2cfg_path)
        q2c = get(q2, "config", q2)
        q2N    = get(q2c, "N", nothing)
        q2seed = get(q2c, "master_seed", nothing)
        if q2N !== nothing && q2N != cfg.N && !cfg.allow_n_mismatch
            throw(ArgumentError("Q2 measured its landmarks at N=$q2N but this config has N=$(cfg.N). " *
                                "g*_eig is strongly N-dependent for alpha < 2, so the landmarks would " *
                                "be silently wrong. Set allow_n_mismatch=true only for a path test."))
        end
        if q2seed !== nothing && q2seed != cfg.master_seed
            throw(ArgumentError("master_seed mismatch: Q2 run used $q2seed, this config has " *
                                "$(cfg.master_seed). The seeds would not reproduce Q2's networks."))
        end
    end
    return nothing
end

# Same body as the Q2 method; dispatch keeps the two configs independent.
function draw_W0(cfg::Q1Config, alpha::Float64, seed::Integer)
    Random.seed!(seed)
    return RNN(cfg.N, 1.0, make_symmetric_stable_sampler(alpha), tanh)
end

# =====================================================================================
# The measured gain ladder
# =====================================================================================

"""
    load_landmarks(cfg) -> Dict{Tuple{Float64,Int}, NamedTuple}

Per-realization `g*_eig` and `g*_MLE` from the completed Q2 run, keyed by `(alpha, realization)`.

This is what makes the gain ladder *measured* rather than theoretical. It is only valid because
Q1 reuses Q2's `master_seed` and `N`: the seed check in `verify.jl` proves the networks really
are the same ones.
"""
function load_landmarks(cfg::Q1Config)
    df = CSV.read(joinpath(cfg.q2_run_dir, "units.csv"), DataFrame)
    lm = Dict{Tuple{Float64,Int},NamedTuple}()
    for row in eachrow(df)
        lm[(Float64(row.alpha), Int(row.realization))] =
            (; seed = Int(row.seed), rho = Float64(row.rho_W0),
             g_eig = Float64(row.g_star_eig), g_mle = Float64(row.g_star_mle))
    end
    return lm
end

"""
    gain_ladder(cfg, g_eig, g_mle) -> (gs, us, regimes, labels)

The 12 gains for one realization, their position `u` on the relative coordinate that puts `u = 0`
at `g*_eig` and `u = 1` at `g*_MLE`, a regime, and a stable rung label.

Spacing is multiplicative outside the window and linear inside it.

**`u` is a diagnostic, not a pooling key.** The window width `g*_MLE - g*_eig` varies enormously
between draws (the Q2 ratio runs from 1.02 to 5.77), so the same rung lands at wildly different
`u`: `g*_eig x 0.70` is `u = -8` for a narrow-window realization and `u = -0.16` for a wide one.
Aggregate across realizations by `gain_index`/`label` -- which name the same rung for everyone --
and read `u` only to see how wide that network's window actually was.
"""
function gain_ladder(cfg::Q1Config, g_eig::Float64, g_mle::Float64)
    (isfinite(g_eig) && isfinite(g_mle) && g_mle > g_eig) ||
        throw(ArgumentError("need finite g_eig < g_mle, got $g_eig / $g_mle"))
    w = g_mle - g_eig
    gs, us, rg, lab = Float64[], Float64[], String[], String[]
    push_g!(g, regime, l) =
        (push!(gs, g); push!(us, (g - g_eig) / w); push!(rg, regime); push!(lab, l))

    for f in cfg.ordered_factors; push_g!(g_eig * f, "ordered", "eig x $f"); end
    push_g!(g_eig, "g_eig", "g*_eig")
    for u in cfg.window_us;       push_g!(g_eig + u * w, "window", "u = $u"); end
    push_g!(g_mle, "g_mle", "g*_MLE")
    for f in cfg.chaotic_factors; push_g!(g_mle * f, "chaotic", "mle x $f"); end
    return gs, us, rg, lab
end

# =====================================================================================
# Recording into caller-owned buffers
# =====================================================================================

"""
    strided_recorder(buf, stride) -> Function

A `run_simulation!` recorder that writes every `stride`-th state into a **preallocated** buffer.

`create_strided_trajectory_recorder` allocates its own matrix per call; here the buffer is
allocated once per worker and reused across every unit, so a 384-unit sweep performs
`nthreads()` allocations rather than 384.

`run_simulation!` calls the recorder with `t - warmup_T`, so `t` below is already warmup-relative.
"""
function strided_recorder(buf::AbstractMatrix, stride::Int)
    ncols = size(buf, 2)
    return function (state::AbstractVector, t::Int)
        if t % stride == 0
            k = div(t, stride)
            if k <= ncols
                @views buf[:, k] .= state
            end
        end
    end
end

# =====================================================================================
# One unit = one (alpha, realization, gain)
# =====================================================================================

"""
    run_unit(cfg, alpha, r, gi, lm, X, Xp) -> (rows, unit)

Simulate one driven network at the `gi`-th gain of its ladder and measure every (M, repeat).

`X` and `Xp` are caller-owned buffers, reused across units: `X` receives the strided trajectory,
`Xp` holds it with rows permuted so each M is a contiguous prefix.

`rows` is one record per (M, repeat); `unit` is the per-gain diagnostic record. Note the gain is
reconstructed from the Q2 landmarks rather than stored, so a unit is fully determined by
`(alpha, r, gi)`.
"""

# Resolved once per process, not per unit: `git rev-parse` is a fork+exec and a sweep
# writes one recording per unit. Empty string if this is not a git checkout.
const GIT_SHA = Ref{String}("")
function _git_sha()
    isempty(GIT_SHA[]) || return GIT_SHA[]
    GIT_SHA[] = try
        strip(read(`git -C $(@__DIR__) rev-parse HEAD`, String))
    catch
        ""
    end
    return GIT_SHA[]
end

function run_unit(cfg::Q1Config, alpha::Float64, r::Int, gi::Int,
                  lm::Dict{Tuple{Float64,Int},NamedTuple},
                  X::Matrix{Float64}, Xp::Matrix{Float64};
                  dataset::AbstractString = "")
    e = lm[(alpha, r)]
    gs, us, rgs, labs = gain_ladder(cfg, e.g_eig, e.g_mle)
    g, u, regime, label = gs[gi], us[gi], rgs[gi], labs[gi]

    rnn = draw_W0(cfg, alpha, e.seed)
    # rho is NOT recomputed here: eigvals of an N x N matrix costs ~30 s and would dominate a
    # sweep that reconstructs the same W0 once per gain. Q2 already measured it, and verify.jl
    # checks our draw against it (verification #2).
    set_gain!(rnn, g)
    reset_state!(rnn)

    t_sim = @elapsed run_simulation!(rnn, total_T(cfg), Quenched();
                                     inputs   = make_white_noise_input(cfg.N, cfg.sigma),
                                     warmup_T = cfg.warmup_T,
                                     recorder = strided_recorder(X, cfg.stride))

    # Saturation / collapse diagnostics (verification #4 and #5 read these).
    mean_abs = mean(abs, X)
    max_abs  = maximum(abs, X)
    sat_frac = count(x -> abs(x) > 0.99, X) / length(X)   # fraction of samples pinned against tanh
    # estimate_T_eff is O(neurons * lags), so probe a subsample rather than all N.

    # ---- the recording -------------------------------------------------------------
    # Saved HERE, not in run_sweep: X is a thread-local buffer that the next unit on this
    # thread overwrites, so this is the only moment it exists. What is written is EXACTLY
    # the matrix the metrics below see -- not a downsampled copy -- which is what makes
    # the recomputed-vs-inline equivalence check meaningful. The knob for file size is
    # cfg.stride, which shortens X itself and so shortens what was measured too.
    if cfg.save_trajectories && !isempty(dataset)
        rec_id = recording_id(alpha = alpha, realization = r, gain_index = gi,
                              drive = "driven")
        row = write_recording(dataset, rec_id, X, zeros(cfg.N);
                meta = (alpha = alpha, realization = r, seed = e.seed, rho_W0 = e.rho,
                        gain_index = gi, g = g, label = label, u = u,
                        g_star_eig = e.g_eig, g_star_mle = e.g_mle,
                        stride = cfg.stride, warmup_T = cfg.warmup_T,
                        total_T = total_T(cfg),
                        drive = "driven", sigma = cfg.sigma, x0_scale = 0.0,
                        git_sha = GIT_SHA[]))
        append_index!([row])
    end

    probe_rng = MersenneTwister(hash((e.seed, :probe)) % typemax(Int32))
    probe     = randperm(probe_rng, cfg.N)[1:min(cfg.tau_n_probe, cfg.N)]
    te        = estimate_T_eff(view(X, probe, :))

    rows = NamedTuple[]
    pr_full = nothing          # M = N: PR is permutation-invariant, so compute it once
    t_met = @elapsed for rep in 1:cfg.n_repeats
        rng  = MersenneTwister(hash((e.seed, :perm, rep)) % typemax(Int32))
        perm = randperm(rng, cfg.N)
        permute_rows!(Xp, X, perm)
        for M in cfg.m_values
            Xs = @view Xp[1:M, :]
            prm = if M == cfg.N
                pr_full === nothing && (pr_full = pr_metrics(Xs, cfg))
                pr_full
            else
                pr_metrics(Xs, cfg)
            end
            sv = svca_metrics(Xs, M, cfg, rng)
            base = (; alpha, realization = r, gain_index = gi, g, u, regime, label,
                    M, repeat = rep, seed = e.seed,
                    pr_cov_sb_over_m = get(prm, :pr_cov_sb, missing) / M)
            push!(rows, merge(base, prm, sv))
        end
    end

    unit = (; alpha, realization = r, gain_index = gi, g, u, regime, label, seed = e.seed,
            rho_W0 = e.rho, g_star_eig = e.g_eig, g_star_mle = e.g_mle,
            mean_abs, max_abs, sat_frac, T_eff = te.T_eff, tau_median = te.tau_median,
            n_record = cfg.n_record, stride = cfg.stride,
            t_sim = round(t_sim; digits = 2), t_metrics = round(t_met; digits = 2))
    return rows, unit
end

# =====================================================================================
# Sweep
# =====================================================================================

unit_key(alpha, r, gi) = "a$(alpha)_r$(r)_g$(gi)"

"""
    run_sweep(cfg; tag="q1", resume_dir=nothing) -> NamedTuple

Threaded, resumable D(M) sweep.

Units are ordered **realization-major with alpha innermost**, so any prefix of the run -- including
an interrupted one -- carries balanced coverage across alpha and gain. (Q2 learned this the hard
way: `Threads.@threads` hands each worker a contiguous block, so unit ORDER decides what a partial
dataset looks like.)

Work is partitioned into one contiguous chunk per thread explicitly rather than relying on the
scheduler, because each worker allocates its own pair of N x n_record buffers once and reuses them
for every unit in its chunk.
"""
function run_sweep(cfg::Q1Config; tag::String = "q1", resume_dir = nothing)
    validate(cfg)
    lm = load_landmarks(cfg)

    outdir = resume_dir === nothing ?
        joinpath(cfg.output_root, "$(tag)_$(Dates.format(now(), "yyyymmddTHHMMSS"))") :
        resume_dir
    mkpath(outdir)

    # Dataset name for recorded trajectories: the run that produced them, so every
    # recording is traceable back to this run's config.json and state.json. Empty unless
    # recording is on, which is what run_unit checks before writing anything.
    ds = cfg.save_trajectories ? basename(outdir) : ""
    cfg.save_trajectories && _git_sha()
    metrics_path = joinpath(outdir, "metrics.csv")
    units_path   = joinpath(outdir, "units.csv")
    state_path   = joinpath(outdir, "state.json")

    if resume_dir === nothing
        open(joinpath(outdir, "config.json"), "w") do io
            JSON.print(io, Dict("config" => to_dict(cfg),
                                "git_sha" => try strip(read(`git rev-parse HEAD`, String))
                                             catch; "unknown" end,
                                "julia" => string(VERSION),
                                "threads" => Threads.nthreads(),
                                "blas_threads" => BLAS.get_num_threads(),
                                "started" => string(now())), 2)
        end
    end
    state = isfile(state_path) ? JSON.parsefile(state_path) : Dict{String,Any}()

    # Missing landmarks are a hard error: a silently skipped alpha would look like a finished run.
    missing_lm = [(a, r) for r in 1:cfg.n_realizations for a in cfg.alphas
                  if !haskey(lm, (a, r))]
    isempty(missing_lm) ||
        throw(ArgumentError("Q2 run has no landmarks for $(length(missing_lm)) (alpha, r) pairs, " *
                            "e.g. $(first(missing_lm)). Wrong q2_run_dir, or alphas/realizations " *
                            "outside what Q2 measured?"))

    units = [(a, r, gi) for r in 1:cfg.n_realizations
                        for gi in 1:n_gains(cfg)
                        for a in cfg.alphas]
    todo = [u for u in units if get(get(state, unit_key(u...), Dict()), "status", "") != "done"]

    @info "q1 sweep" outdir units = length(units) todo = length(todo) threads = Threads.nthreads() total_T = total_T(cfg)
    isempty(todo) && return (; outdir, n_done = 0)

    lk = ReentrantLock()
    t0 = time()
    done = Threads.Atomic{Int}(0)
    nchunks = min(Threads.nthreads(), length(todo))
    bounds = [round(Int, i * length(todo) / nchunks) for i in 0:nchunks]

    Threads.@threads for ci in 1:nchunks
        X  = Matrix{Float64}(undef, cfg.N, cfg.n_record)
        Xp = Matrix{Float64}(undef, cfg.N, cfg.n_record)
        for ui in (bounds[ci] + 1):bounds[ci + 1]
            a, r, gi = todo[ui]
            try
                # All fallible work happens OUTSIDE the lock, so a throw cannot leave a
                # half-appended CSV behind (a Q2 lesson).
                rows, unit = run_unit(cfg, a, r, gi, lm, X, Xp; dataset = ds)
                rdf, udf = DataFrame(rows), DataFrame([unit])
                lock(lk) do
                    CSV.write(metrics_path, rdf; append = isfile(metrics_path))
                    CSV.write(units_path,   udf; append = isfile(units_path))
                    state[unit_key(a, r, gi)] = Dict("status" => "done",
                                                     "elapsed" => unit.t_sim + unit.t_metrics)
                    tmp = state_path * ".tmp"
                    open(tmp, "w") do io; JSON.print(io, state, 2); end
                    mv(tmp, state_path; force = true)
                end
                n = Threads.atomic_add!(done, 1) + 1
                el = time() - t0
                @info "q1 progress" unit = "$n/$(length(todo))" alpha = a realization = r gain_index = gi regime = unit.regime mean_abs = round(unit.mean_abs; digits = 4) eta_h = round(el / n * (length(todo) - n) / 3600; digits = 2)
            catch err
                @warn "unit failed" alpha = a realization = r gain_index = gi exception = (err, catch_backtrace())
                lock(lk) do
                    state[unit_key(a, r, gi)] = Dict("status" => "error",
                                                     "error" => sprint(showerror, err))
                    tmp = state_path * ".tmp"
                    open(tmp, "w") do io; JSON.print(io, state, 2); end
                    mv(tmp, state_path; force = true)
                end
            end
        end
    end

    @info "q1 sweep done" outdir elapsed_h = round((time() - t0) / 3600; digits = 2) n_done = done[]
    return (; outdir, n_done = done[])
end
