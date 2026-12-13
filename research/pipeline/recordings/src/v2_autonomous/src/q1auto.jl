# q1auto.jl — Q1 v2: D(M) for an AUTONOMOUS network — no input at all.
#
# v1 drives every network with fixed-sigma white noise and measures the dimensionality of the
# DRIVEN RESPONSE. That was deliberate (deliberates/q1_initial_run_plan.md:97: "Driven, not
# autonomous... The landmarks stay autonomous properties of W; we measure the dimensionality of
# the driven response at those landmarks. The writeup must not conflate the two.").
#
# This study removes the input, which closes exactly that gap: g*_eig, g*_MLE, the marginal
# plateau and lambda = ln(g/g*_eig) are all properties of the AUTONOMOUS network, so v1 plotted a
# driven measurement against an autonomous gain axis. Here both are the same system.
#
# THREE CHANGES FROM v1 AND NOTHING ELSE:
#
#   1. inputs = nothing throughout, warmup included (src/simulate.jl:85 has a dedicated
#      zero-allocation driveless loop, so the engine needed no change).
#   2. The state starts at x0_scale .* randn(N) instead of zeros. x = 0 is an EXACT fixed point
#      of x <- tanh(Wx), so v1's reset_state!(rnn) would leave an autonomous run identically zero
#      at every gain. `validate` refuses autonomous && x0_scale == 0 for that reason.
#   3. Two new per-unit diagnostics, drift_var_ratio and min_var. Below chaos onset an autonomous
#      network RELAXES, and a slowly-decaying plateau rung can still return a finite PR that is
#      really a measure of the decay. compute_pr_split_block assumes stationarity
#      (src/analysis/participation.jl:157) and SVCA's interleaved time split does too, so that
#      assumption is now measured per unit rather than hoped for.
#
# Everything else -- N, the Q2 v2 seeds and landmarks, the gain ladder, the M grid, n_repeats,
# warmup_T, n_record, stride and all three metrics -- is v1's, unchanged, so autonomous-vs-driven
# is a paired comparison on identical W at identical g.
#
# WHAT TO EXPECT: most of the ladder returns NO NUMBER. The three subcritical rungs relax to the
# origin (0.95^2000 ~ 1e-45), variance underflows, and compute_pr_split_block returns
# (pr = NaN, collapsed = true). Those rungs are kept on purpose: they mark where an autonomous
# measurement stops existing, which the driven run cannot show.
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

# This study owns its own results/ tree and writes nowhere else. v1's results/sweeps + results/conj
# split exists because v1 has runs to conjoin; there is one run here, so runs sit directly under
# results/ and the path says which study produced them.
const Q1_RESULTS_ROOT = abspath(joinpath(@__DIR__, "..", "results"))
const Q1_OUTPUT_ROOT  = Q1_RESULTS_ROOT
const Q1_CONJ_ROOT    = joinpath(Q1_RESULTS_ROOT, "conj")

# The completed 150-realization Q2 Mode B sweep: 1350 units, zero failures. Its units.csv is the
# lookup table for per-realization g*_eig and g*_MLE.
#
# THE LADDER IS STILL ANCHORED ON v2, ON PURPOSE. Q2 v3 corrected g*_MLE (v2 took the FIRST raw
# sign change on the probe ladder, which near g*_eig is convergence noise), and v3 is also the
# autonomous measurement, so v3 is the better number. But re-anchoring would move every rung off
# v1's gains and destroy the paired autonomous-vs-driven comparison this study exists to make.
# So: anchor on v2, and record v3's g*_MLE and the v3 window coordinate ALONGSIDE each unit. That
# makes re-anchoring later a read-time recompute of u, with no re-simulation.
const DEFAULT_Q2_RUN = abspath(joinpath(@__DIR__, "..", "..", "..", "q2_critical_gain", "v2",
                                        "results", "q2v2_mle_20261102T120953"))
const DEFAULT_Q2_V3_RUN = abspath(joinpath(@__DIR__, "..", "..", "..", "q2_critical_gain", "v3",
                                           "results", "q2v3_20261118T162235"))

# MUST match the seed the Q2 run was launched with (its own DEFAULT_MASTER_SEED is different).
const Q2_RUN_MASTER_SEED = 20_261_102

"""
    Q1Config(; kwargs...)

Configuration for a Q1 D(M) sweep. Defaults are the initial demo grid.
"""
Base.@kwdef struct Q1Config
    # For `family = "levy"` this is the alpha grid. For every other family it is that
    # family's single shape parameter -- sigma for `lognormal`, lambda for the spatial sums
    # -- because the Q2 landmark table is keyed (shape parameter, realization) and these
    # recordings have to land on the networks those landmarks were measured on.
    alphas::Vector{Float64} = [2.0]   # alpha=2 only: Gaussian weights, the cleanest case
    N::Int                  = 2000
    n_realizations::Int     = 8

    # --- which weight law (src/weight_families.jl) ---
    # The landmark run's family.json says which one its units.csv describes; passing a
    # different one here would record networks whose landmarks were never measured.
    family::String       = "levy"
    family_side::Int      = 55    # spatial sums only: the sheet is family_side^2 == N
    family_lambda::Float64 = 1.0  # spatial sums only: the exp(-r/lambda) decay length
    family_sigma::Float64  = 1.0  # lognormal_plus_spatial only: the tail, held fixed
    family_lambda2::Float64 = 3.0 # dog_spatial only: the surround width, held fixed
    family_degree::Float64  = 50.0 # sparse_dale only: mean in-degree, held fixed
    family_exc_frac::Float64 = 0.8 # sparse_dale only: excitatory fraction, held fixed

    # --- gain ladder, in units of the realization's own measured landmarks ---
    ordered_factors::Vector{Float64} = [0.70, 0.85, 0.95]   # x g*_eig
    # Window sampling is deliberately dense at the LOW end. The pilot found that PR collapses from
    # ~127 to ~2.5 between u = 0 and u = 0.25 at alpha >= 1.9 -- the whole dimensionality collapse
    # happens in the first quarter of the window, so uniform spacing would step right over it.
    window_us::Vector{Float64}       = [0.05, 0.10, 0.25, 0.50, 0.75]
    chaotic_factors::Vector{Float64} = [1.05, 1.15, 1.35, 1.70]  # x g*_MLE
    # APPENDED after chaotic_factors, so rungs 1..14 keep v1's indices AND v1's gains exactly and
    # the pairing survives. The chaotic region is the only place an autonomous network sustains
    # activity at all, and v1 samples it with 4 rungs because it did not need more -- a driven
    # network produces data everywhere. These 4 are where this study's curves actually live.
    extra_chaotic_factors::Vector{Float64} = [1.10, 1.25, 1.50, 2.00]  # x g*_MLE, rungs 15..18

    # --- subsets ---
    m_values::Vector{Int} = [8, 16, 32, 64, 128, 256, 512, 1024, 2000]
    n_repeats::Int        = 10    # index permutations per realization; subsets nest within each

    # --- drive ---
    # THE ONE THING THIS STUDY CHANGES. With autonomous = true the network is run with
    # inputs = nothing and `sigma` is ignored entirely.
    autonomous::Bool = true
    # Autonomous only. x = 0 is an EXACT fixed point of x <- tanh(Wx), so an autonomous run
    # started from v1's reset_state!(rnn) (which zeroes the state, src/simulate.jl:13) would stay
    # identically zero at EVERY gain -- a silently empty sweep, not an error. 0.1 is
    # STATE_INIT_SCALE from q2_critical_gain/v3/src/q2.jl:49, already validated in this project.
    # `validate` refuses autonomous && x0_scale <= 0.
    x0_scale::Float64 = 0.1
    sigma::Float64 = 0.01   # DRIVEN MODE ONLY (autonomous = false), kept so the same code can
                            # reproduce v1 for a control. Large enough to excite the subcritical
                            # regime, small enough to keep tanh near-linear.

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
    # Set false (--no-metrics) for a COLLECTION run: simulate, record, and skip the
    # (M, repeat) ladder entirely. Everything it computes is a pure function of the saved X,
    # so research/pipeline/metrics/run_metrics.jl reproduces it later from the files -- at N=3000 the ladder
    # is most of the per-unit cost, and paying it during a recording sweep buys numbers we can
    # regenerate. The cheap per-unit DIAGNOSTICS (saturation, drift_var_ratio, min_var, T_eff)
    # are NOT skipped: they are three passes over X, and drift_var_ratio is the only record of
    # whether a rung was still decaying when the window closed.
    compute_metrics::Bool = true

    # --- reproducibility / output ---
    master_seed::Int    = Q2_RUN_MASTER_SEED
    q2_run_dir::String  = DEFAULT_Q2_RUN         # the ANCHOR (v2) -- read-only
    q2_v3_run_dir::String = DEFAULT_Q2_V3_RUN    # recorded alongside (v3) -- read-only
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
                          length(cfg.chaotic_factors) + length(cfg.extra_chaotic_factors)

to_dict(cfg::Q1Config) =
    Dict{String,Any}(String(f) => getfield(cfg, f) for f in fieldnames(Q1Config))

function validate(cfg::Q1Config)
    cfg.N > 1 || throw(ArgumentError("N must be > 1"))
    cfg.family in FAMILY_NAMES ||
        throw(ArgumentError("unknown family $(repr(cfg.family)); have: $(join(FAMILY_NAMES, ", "))"))
    # (0,2] is the stability index's range and binds only the alpha-stable family. For the
    # others `alphas` carries sigma or lambda, which are merely positive.
    if cfg.family == "levy"
        all(a -> 0 < a <= 2, cfg.alphas) || throw(ArgumentError("alphas must lie in (0, 2]"))
    elseif cfg.family != "gauss"
        # `gauss` has no shape parameter and carries a 0.0 placeholder axis, so the
        # positivity rule would reject the control family outright.
        all(a -> a > 0, cfg.alphas) ||
            throw(ArgumentError("the $(cfg.family) shape parameter must be > 0"))
    end
    !needs_sheet(cfg.family) || cfg.family_side^2 == cfg.N ||
        throw(ArgumentError("family $(cfg.family) needs family_side^2 == N, but " *
                            "$(cfg.family_side)^2 = $(cfg.family_side^2) and N = $(cfg.N)"))
    cfg.n_realizations >= 1 || throw(ArgumentError("n_realizations must be >= 1"))
    cfg.n_repeats >= 1 || throw(ArgumentError("n_repeats must be >= 1"))
    isempty(cfg.m_values) && throw(ArgumentError("m_values must not be empty"))
    all(m -> 1 <= m <= cfg.N, cfg.m_values) ||
        throw(ArgumentError("every M must satisfy 1 <= M <= N=$(cfg.N)"))
    issorted(cfg.m_values) || throw(ArgumentError("m_values must be sorted ascending"))
    cfg.stride >= 1 || throw(ArgumentError("stride must be >= 1"))
    cfg.n_record >= 100 || throw(ArgumentError("n_record must be >= 100"))
    # sigma is only meaningful when there IS a drive.
    cfg.autonomous || cfg.sigma > 0 ||
        throw(ArgumentError("sigma must be > 0 in driven mode (autonomous = false)"))
    # The guard that matters. x = 0 is a fixed point of tanh(Wx): an autonomous run from zero
    # stays zero at every gain, producing a sweep of NaNs that looks like a physics result.
    !cfg.autonomous || cfg.x0_scale > 0 ||
        throw(ArgumentError("autonomous = true needs x0_scale > 0: x = 0 is an exact fixed " *
                            "point of tanh(Wx), so the run would be identically zero at every gain"))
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

# Dispatches through the package so the landmark sweep and this one build byte-identical
# networks from the same seed; `alpha` is the family's shape parameter (alpha / sigma / lambda).
# The seed comes from the Q2 units.csv row, never from a local hash, which is what guarantees
# the network recorded here is the network whose landmarks were measured there.
draw_W0(cfg::Q1Config, alpha::Float64, seed::Integer) =
    build_family_rnn(cfg.family, cfg.N, alpha, seed;
                     side = cfg.family_side, lambda = cfg.family_lambda,
                     sigma = cfg.family_sigma, lambda2 = cfg.family_lambda2,
                     degree = cfg.family_degree, exc_frac = cfg.family_exc_frac)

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
    v3 = load_v3_mle(cfg)
    lm = Dict{Tuple{Float64,Int},NamedTuple}()
    n_skip = 0
    for row in eachrow(df)
        # A Q2 unit whose onset is NOT a single resolved gain is dropped here rather than
        # carried as NaN. Q2 excludes ~30-45% of units at low alpha (start_multistable,
        # bisect_inconsistent) -- that is its normal yield, not a failure -- and gain_ladder
        # throws on a non-finite or non-ordered pair, so keeping them would abort the sweep
        # one unit at a time instead of being handled once, here.
        excl = hasproperty(df, :excluded) && (row.excluded === true || row.excluded == 1)
        g_eig, g_mle = Float64(row.g_star_eig), Float64(row.g_star_mle)
        if excl || !(isfinite(g_eig) && isfinite(g_mle) && g_mle > g_eig)
            n_skip += 1
            continue
        end
        key = (Float64(row.alpha), Int(row.realization))
        lm[key] = (; seed = Int(row.seed), rho = Float64(row.rho_W0),
                   g_eig = g_eig, g_mle = g_mle,
                   g_mle_v3 = get(v3, key, NaN))
    end
    n_skip > 0 && @info "landmarks" usable = length(lm) skipped = n_skip
    return lm
end

"""
    load_v3_mle(cfg) -> Dict{Tuple{Float64,Int}, Float64}

Q2 **v3**'s `g*_MLE` per `(alpha, realization)`, for recording alongside each unit. Excluded v3
units map to `NaN`, never to a number: v3 flags a unit as excluded precisely when its onset is not
a single gain, so substituting one would invent a landmark the measurement refused to give.

Read-only, and non-fatal: a missing v3 run warns and yields an empty table rather than aborting,
because the anchor is v2 and the sweep does not depend on this.
"""
function load_v3_mle(cfg::Q1Config)
    out = Dict{Tuple{Float64,Int},Float64}()
    path = joinpath(cfg.q2_v3_run_dir, "units.csv")
    if !isfile(path)
        @warn "Q2 v3 units.csv not found; g_star_mle_v3 will be NaN" path
        return out
    end
    df = CSV.read(path, DataFrame)
    for row in eachrow(df)
        excl = hasproperty(df, :excluded) && (row.excluded === true || row.excluded == 1)
        out[(Float64(row.alpha), Int(row.realization))] =
            excl ? NaN : Float64(row.g_star_mle)
    end
    return out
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
    # APPENDED LAST so rungs 1..14 keep v1's indices and gains bitwise. verify.jl check 3 asserts
    # exactly that against v1's units.csv.
    for f in cfg.extra_chaotic_factors; push_g!(g_mle * f, "chaotic", "mle x $f"); end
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
    autonomous_x0(cfg, seed) -> Vector{Float64}

The initial state for an autonomous run: `x0_scale .* randn(N)`, drawn from an RNG seeded on the
NETWORK's Q2 seed alone.

Keyed on the seed and nothing else, so every gain rung of a given network starts from the SAME
`x0` and `D(g)` is a curve for one system rather than a curve confounded with a changing start.
That is the same correction Q2 v3 made to v2 (`q2_critical_gain/v3/src/q2.jl`: seed the start per
NETWORK, not per gain).

`x = 0` is an exact fixed point of `x <- tanh(Wx)`, which is why this exists at all: without it an
autonomous run never leaves the origin, at any gain.
"""
function autonomous_x0(cfg::Q1Config, seed::Integer)
    rng = MersenneTwister(hash((seed, :x0)) % typemax(Int32))
    return cfg.x0_scale .* randn(rng, cfg.N)
end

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

    # The autonomous branch. Two separate calls rather than a ternary on `inputs`, so each call
    # site stays type-stable and dispatches straight into its own _run_loop! (src/simulate.jl:85
    # for the driveless one, which allocates nothing per step).
    x0 = autonomous_x0(cfg, e.seed)
    t_sim = if cfg.autonomous
        reset_state!(rnn, x0)
        @elapsed run_simulation!(rnn, total_T(cfg), Quenched();
                                 inputs   = nothing,
                                 warmup_T = cfg.warmup_T,
                                 recorder = strided_recorder(X, cfg.stride))
    else
        reset_state!(rnn)
        @elapsed run_simulation!(rnn, total_T(cfg), Quenched();
                                 inputs   = make_white_noise_input(cfg.N, cfg.sigma),
                                 warmup_T = cfg.warmup_T,
                                 recorder = strided_recorder(X, cfg.stride))
    end

    # Saturation / collapse diagnostics (verification #4 and #5 read these).
    mean_abs = mean(abs, X)
    max_abs  = maximum(abs, X)
    sat_frac = count(x -> abs(x) > 0.99, X) / length(X)   # fraction of samples pinned against tanh

    # STATIONARITY, measured rather than assumed. An autonomous network below chaos onset RELAXES,
    # and near the marginal plateau it relaxes SLOWLY -- slowly enough that a recording window can
    # still contain visible activity. compute_pr_split_block assumes stationarity across its two
    # time blocks (src/analysis/participation.jl:157) and compute_svca_spectrum's interleaved
    # train/test time split assumes it too, so without this a decaying rung returns a finite PR
    # that is really a measure of the decay and nothing in the output would say so.
    #   ~1    stationary -- the trajectory is on an attractor
    #   << 1  still decaying -- any D here describes a transient, not a steady state
    halfT   = div(size(X, 2), 2)
    v_early = mean(var(view(X, :, 1:halfT), dims = 2))
    v_late  = mean(var(view(X, :, (halfT + 1):size(X, 2)), dims = 2))
    drift_var_ratio = v_early > 0 ? v_late / v_early : NaN
    # Collapse margin: compute_pr_split_block declares collapse below var_tol = 1e-8
    # (participation.jl:166-170), so this says how close the quietest neuron is to that line.
    min_var = minimum(var(X, dims = 2))

    # ---- the recording -------------------------------------------------------------
    # Saved HERE, not in run_sweep: X is a thread-local buffer that the next unit on this
    # thread overwrites, so this is the only moment it exists. What is written is EXACTLY
    # the matrix the metrics below see -- not a downsampled copy -- which is what makes
    # the recomputed-vs-inline equivalence check meaningful. The knob for file size is
    # cfg.stride, which shortens X itself and so shortens what was measured too.
    if cfg.save_trajectories && !isempty(dataset)
        # x0 is the AUTONOMOUS start vector and is only the real initial state when
        # cfg.autonomous; the driven branch above calls reset_state!(rnn), i.e. x = 0
        # (src/simulate.jl:13). Recording x0 unconditionally would stamp every driven
        # recording with a starting state that was never used. v1 writes zeros(cfg.N).
        row = write_recording(X, cfg.autonomous ? x0 : zeros(cfg.N);
                meta = (drive = (cfg.autonomous ? "autonomous" : "driven"),
                        # `alpha` is MISSING off the alpha-stable family: these networks have
                        # no stability index, and writing sigma or lambda there would let any
                        # analysis grouping on alpha silently pool lognormal sigma=1.0 with
                        # Levy alpha=1.0. Missing writes as JSON null and as an empty CSV
                        # field, so `float(row["alpha"])` raises rather than returning a
                        # number -- the failure is loud. NOT NaN: NaN is outside the JSON
                        # spec, and JSON.print refuses it, which leaves an empty config.json
                        # and no index row at all.
                        family = cfg.family, family_param = alpha,
                        alpha = (cfg.family == "levy" ? alpha : missing),
                        realization = r, gain_index = gi, label = label,
                        dataset = dataset, seed = e.seed, rho_W0 = e.rho,
                        g = g, u = u,
                        g_star_eig = e.g_eig, g_star_mle = e.g_mle,
                        stride = cfg.stride, warmup_T = cfg.warmup_T,
                        total_T = total_T(cfg),
                        sigma = (cfg.autonomous ? 0.0 : cfg.sigma),
                        x0_scale = (cfg.autonomous ? cfg.x0_scale : 0.0),
                        git_sha = GIT_SHA[]))
        append_index!([row])
    end

    # estimate_T_eff is O(neurons * lags), so probe a subsample rather than all N.
    probe_rng = MersenneTwister(hash((e.seed, :probe)) % typemax(Int32))
    probe     = randperm(probe_rng, cfg.N)[1:min(cfg.tau_n_probe, cfg.N)]
    te        = estimate_T_eff(view(X, probe, :))

    rows = NamedTuple[]
    pr_full = nothing          # M = N: PR is permutation-invariant, so compute it once
    t_met = @elapsed for rep in 1:(cfg.compute_metrics ? cfg.n_repeats : 0)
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
            g_star_mle_v3 = e.g_mle_v3,
            u_v3 = isfinite(e.g_mle_v3) ? (g - e.g_eig) / (e.g_mle_v3 - e.g_eig) : NaN,
            autonomous = cfg.autonomous, x0_scale = cfg.autonomous ? cfg.x0_scale : 0.0,
            mean_abs, max_abs, sat_frac, drift_var_ratio, min_var,
            T_eff = te.T_eff, tau_median = te.tau_median,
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
function run_sweep(cfg::Q1Config; tag::String = "q1auto", resume_dir = nothing)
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

    # `n_realizations` means "the first n realizations WITH A USABLE LANDMARK", not `1:n`.
    # Q2's usable realizations are not contiguous -- at alpha=1.0, N=3000 they came out
    # [2, 4, 5, 6] -- so iterating 1:n would demand landmarks Q2 deliberately refused to give.
    # The index itself is kept as Q2 assigned it, because unit_seed = hash((master_seed, alpha,
    # realization)) IS the network: renumbering to 1..n would silently change which networks
    # were simulated while making the output look tidy.
    sel = Dict{Float64,Vector{Int}}()
    short = String[]
    for a in cfg.alphas
        rs = sort([r for (aa, r) in keys(lm) if aa == a])
        length(rs) >= cfg.n_realizations ||
            push!(short, "alpha $a: $(length(rs)) usable, need $(cfg.n_realizations)")
        sel[a] = rs[1:min(cfg.n_realizations, length(rs))]
    end
    isempty(short) || throw(ArgumentError(
        "not enough usable Q2 landmarks:\n  " * join(short, "\n  ") *
        "\nMeasure more realizations (resume the Q2 run with a larger --n-realizations; " *
        "the fingerprint does not cover it, so the top-up is additive), or lower " *
        "--n-realizations here."))
    for a in cfg.alphas
        @info "realizations selected" alpha = a realizations = sel[a]
    end

    units = [(a, sel[a][i], gi) for i in 1:cfg.n_realizations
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
