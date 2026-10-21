# constants.jl — every tunable value of the D(M) pipeline, plus the DMConfig that carries them.
#
# EDIT THIS FILE to change pipeline defaults. `DMConfig` takes its field defaults from the
# `DEFAULT_*` constants below, so a script or the CLI can override any single value without
# touching this file:
#
#     cfg = DMConfig(alpha = 1.75, g_ratio = 1.0, N = 2000)
#
# Hardcoded for now (deliberately not configurable): tanh activation, discrete post-activation
# dynamics x_{t+1} = tanh(W x_t + input), and Quenched (fixed-W) weights.

using Dates, JSON, Random

# ===== Model =====
const DEFAULT_N        = 1000      # network size
const DEFAULT_ALPHA    = 2.0       # Lévy stability index α (α = 2 ⇒ Gaussian)
const DEFAULT_G_RATIO  = 1.0       # g / g*, the condition axis

# ===== g* (estimated per realization) =====
const DEFAULT_G_STAR_METHOD      = :eigen        # :eigen (first unit-circle crossing) | :mle (first zero crossing)
const DEFAULT_G_STAR_MLE_BRACKET = (0.2, 5.0)    # gain bracket searched by the :mle bisection
const DEFAULT_G_STAR_MLE_TOL     = 1e-3          # bracket width at which bisection stops
const DEFAULT_G_STAR_MLE_T       = 2000          # total steps per MLE evaluation
const DEFAULT_G_STAR_MLE_WARMUP  = 500           # warmup steps per MLE evaluation
const DEFAULT_G_STAR_MLE_MAXITER = 25            # max bisection iterations

# ===== Simulation =====
const DEFAULT_T_TOTAL          = 11_000  # TOTAL steps; warmup is counted INSIDE this
const DEFAULT_WARMUP_T         = 1_000   # burn-in discarded; recorded length = T_TOTAL - WARMUP_T
const DEFAULT_STATE_INIT_SCALE = 0.1     # σ of the initial state (must be > 0: x = 0 is a tanh fixed point)
const DEFAULT_INPUT_STD        = 0.0     # std of the zero-mean Gaussian input; 0.0 ⇒ autonomous
const DEFAULT_RECORD_STRIDE    = 1       # 1 = record every step; > 1 = strided recording

# ===== Realizations & subsampling =====
const DEFAULT_N_REALIZATIONS  = 10        # networks per condition (the unit of replication)
const DEFAULT_N_SUBSAMPLES    = 10        # random subsample repeats per M
const DEFAULT_M_GRID_MODE     = :log      # :log | :linear | :explicit
const DEFAULT_M_MIN           = 50        # smallest M on the grid
const DEFAULT_M_N_POINTS      = 10        # number of M values (:log / :linear)
const DEFAULT_M_GRID_EXPLICIT = Int[]     # used when M_GRID_MODE === :explicit
const DEFAULT_INCLUDE_FULL_N  = true      # include M = N as the full-network reference point

# ===== Metrics =====
# Only the three metrics are wired up; any subset can be selected per run.
const AVAILABLE_METRICS = (:pr_cov, :svca_slope, :svca_n90)
const DEFAULT_METRICS   = (:pr_cov, :svca_slope, :svca_n90)

const DEFAULT_PR_VAR_TOL = 1e-8          # collapse threshold on mean per-neuron variance

const DEFAULT_SVCA_N_SPLIT_ROUNDS      = 3      # neuron splits averaged per SVCA spectrum
const DEFAULT_SVCA_BLOCK_LEN           = 50     # interleaved train/test block length (> autocorr time)
const DEFAULT_SVCA_K_MIN               = 1      # first SVC index in the log-log fit
const DEFAULT_SVCA_K_MAX               = 25     # last SVC index — MUST be ≤ M_MIN/2 and fixed across M
const DEFAULT_SVCA_MIN_N_POINTS        = 10     # minimum positive points required to fit
const DEFAULT_SVCA_EXPLAINED_THRESHOLD = 0.90   # the "90%" in #SVCs explaining 90%
const DEFAULT_SVCA_SVAR_TOL            = 1e-12  # degenerate-spectrum threshold

const DEFAULT_DROP_COLLAPSED = true  # exclude collapsed runs from means (they are always counted)

# ===== Reproducibility =====
const DEFAULT_MASTER_SEED            = 20_261_021  # all realization seeds derive from this
const DEFAULT_SAVE_SUBSAMPLE_INDICES = false       # persist the exact neuron indices drawn

# ===== Execution / output =====
const DEFAULT_OUTPUT_ROOT          = abspath(joinpath(@__DIR__, "..", "results"))
const DEFAULT_SAVE_TRAJECTORIES    = false  # keep false: full trajectories are huge
const DEFAULT_SAVE_SUBSAMPLE_LEVEL = false  # also persist every individual subsample draw

# =====================================================================================
# Configuration object
# =====================================================================================

"""
    DMConfig(; kwargs...)

Resolved configuration for one D(M) run (one condition = one `(alpha, g_ratio)` pair).
Every field defaults to the matching `DEFAULT_*` constant above.
"""
Base.@kwdef struct DMConfig
    # Model
    N::Int               = DEFAULT_N
    alpha::Float64       = DEFAULT_ALPHA
    g_ratio::Float64     = DEFAULT_G_RATIO

    # g*
    g_star_method::Symbol                      = DEFAULT_G_STAR_METHOD
    g_star_mle_bracket::Tuple{Float64,Float64} = DEFAULT_G_STAR_MLE_BRACKET
    g_star_mle_tol::Float64                    = DEFAULT_G_STAR_MLE_TOL
    g_star_mle_T::Int                          = DEFAULT_G_STAR_MLE_T
    g_star_mle_warmup::Int                     = DEFAULT_G_STAR_MLE_WARMUP
    g_star_mle_maxiter::Int                    = DEFAULT_G_STAR_MLE_MAXITER

    # Simulation
    T_total::Int               = DEFAULT_T_TOTAL
    warmup_T::Int              = DEFAULT_WARMUP_T
    state_init_scale::Float64  = DEFAULT_STATE_INIT_SCALE
    input_std::Float64         = DEFAULT_INPUT_STD
    record_stride::Int         = DEFAULT_RECORD_STRIDE

    # Realizations & subsampling
    n_realizations::Int        = DEFAULT_N_REALIZATIONS
    n_subsamples::Int          = DEFAULT_N_SUBSAMPLES
    M_grid_mode::Symbol        = DEFAULT_M_GRID_MODE
    M_min::Int                 = DEFAULT_M_MIN
    M_n_points::Int            = DEFAULT_M_N_POINTS
    M_grid_explicit::Vector{Int} = copy(DEFAULT_M_GRID_EXPLICIT)
    include_full_N::Bool       = DEFAULT_INCLUDE_FULL_N

    # Metrics
    metrics::Vector{Symbol}          = collect(DEFAULT_METRICS)
    pr_var_tol::Float64              = DEFAULT_PR_VAR_TOL
    svca_n_split_rounds::Int         = DEFAULT_SVCA_N_SPLIT_ROUNDS
    svca_block_len::Int              = DEFAULT_SVCA_BLOCK_LEN
    svca_k_min::Int                  = DEFAULT_SVCA_K_MIN
    svca_k_max::Int                  = DEFAULT_SVCA_K_MAX
    svca_min_n_points::Int           = DEFAULT_SVCA_MIN_N_POINTS
    svca_explained_threshold::Float64 = DEFAULT_SVCA_EXPLAINED_THRESHOLD
    svca_svar_tol::Float64           = DEFAULT_SVCA_SVAR_TOL
    drop_collapsed::Bool             = DEFAULT_DROP_COLLAPSED

    # Reproducibility
    master_seed::Int             = DEFAULT_MASTER_SEED
    save_subsample_indices::Bool = DEFAULT_SAVE_SUBSAMPLE_INDICES

    # Execution / output
    output_root::String        = DEFAULT_OUTPUT_ROOT
    save_trajectories::Bool    = DEFAULT_SAVE_TRAJECTORIES
    save_subsample_level::Bool = DEFAULT_SAVE_SUBSAMPLE_LEVEL
end

"""
    m_grid(cfg) -> Vector{Int}

The M values (x-axis) for this run: log-spaced by default between `M_min` and `N`, optionally
linear or an explicit list. `M = N` is appended as the full-network reference unless
`include_full_N` is false.
"""
function m_grid(cfg::DMConfig)
    ms = if cfg.M_grid_mode === :explicit
        copy(cfg.M_grid_explicit)
    elseif cfg.M_grid_mode === :log
        round.(Int, exp.(range(log(cfg.M_min), log(cfg.N); length = cfg.M_n_points)))
    elseif cfg.M_grid_mode === :linear
        round.(Int, range(cfg.M_min, cfg.N; length = cfg.M_n_points))
    else
        throw(ArgumentError("M_grid_mode must be :log, :linear or :explicit, got :$(cfg.M_grid_mode)"))
    end

    ms = filter(m -> cfg.M_min <= m <= cfg.N, unique(ms))
    if cfg.include_full_N
        cfg.N in ms || push!(ms, cfg.N)
    else
        ms = filter(m -> m < cfg.N, ms)
    end
    return sort(unique(ms))
end

"""
    validate(cfg) -> cfg

Throw an `ArgumentError` for any configuration that would silently produce misleading results.
Most importantly: the SVCA log-log fit range must be identical across every M and must fit inside
the smallest subsample (SVCA-4) — otherwise the fitted slope drifts with M on its own.
"""
function validate(cfg::DMConfig)
    cfg.N > 1 || throw(ArgumentError("N must be > 1"))
    cfg.alpha > 0 && cfg.alpha <= 2 || throw(ArgumentError("alpha must be in (0, 2]"))
    cfg.T_total > cfg.warmup_T || throw(ArgumentError("T_total ($(cfg.T_total)) must exceed warmup_T ($(cfg.warmup_T))"))
    cfg.state_init_scale > 0 || throw(ArgumentError("state_init_scale must be > 0 (x = 0 is a tanh fixed point)"))
    cfg.record_stride >= 1 || throw(ArgumentError("record_stride must be ≥ 1"))
    cfg.n_realizations >= 1 || throw(ArgumentError("n_realizations must be ≥ 1"))
    cfg.n_subsamples >= 1 || throw(ArgumentError("n_subsamples must be ≥ 1"))
    cfg.input_std >= 0 || throw(ArgumentError("input_std must be ≥ 0"))

    isempty(cfg.metrics) && throw(ArgumentError("metrics must not be empty"))
    for m in cfg.metrics
        m in AVAILABLE_METRICS ||
            throw(ArgumentError("unknown metric :$m; available: $(AVAILABLE_METRICS)"))
    end

    cfg.g_star_method in (:eigen, :mle) ||
        throw(ArgumentError("g_star_method must be :eigen or :mle, got :$(cfg.g_star_method)"))

    ms = m_grid(cfg)
    isempty(ms) && throw(ArgumentError("M grid is empty — check M_min/M_n_points/M_grid_mode"))
    maximum(ms) <= cfg.N || throw(ArgumentError("M grid exceeds N"))

    if :svca_slope in cfg.metrics || :svca_n90 in cfg.metrics
        m_small = minimum(ms)
        kcap = fld(m_small, 2)   # an SVCA spectrum has only ⌊M/2⌋ components
        cfg.svca_k_max <= kcap || throw(ArgumentError(
            "svca_k_max ($(cfg.svca_k_max)) must be ≤ floor(M_min/2) = $kcap so the log-log fit " *
            "range is identical across every M (SVCA-4). Lower svca_k_max or raise M_min."))
        cfg.svca_k_min >= 1 || throw(ArgumentError("svca_k_min must be ≥ 1"))
        cfg.svca_k_min < cfg.svca_k_max || throw(ArgumentError("svca_k_min must be < svca_k_max"))

        T_rec = fld(cfg.T_total - cfg.warmup_T, cfg.record_stride)
        2 * cfg.svca_block_len <= T_rec || throw(ArgumentError(
            "svca_block_len ($(cfg.svca_block_len)) is too long for the recorded length ($T_rec)"))
    end
    return cfg
end

"""
    to_dict(cfg) -> Dict{String,Any}

JSON-friendly view of the configuration (Symbols and Tuples flattened), used for `config.json`.
"""
function to_dict(cfg::DMConfig)
    d = Dict{String,Any}()
    for f in fieldnames(DMConfig)
        v = getfield(cfg, f)
        d[String(f)] = v isa Symbol            ? String(v)          :
                       v isa Tuple             ? collect(v)         :
                       v isa AbstractVector{Symbol} ? String.(v)    : v
    end
    return d
end

"""
    run_name(cfg, when=now()) -> String

Folder name for a run: the condition plus a timestamp, e.g.
`alpha1.75_gratio1.00_N2000_20261021T143000`.
"""
run_name(cfg::DMConfig, when::DateTime = now()) =
    string("alpha", fixed2(cfg.alpha), "_gratio", fixed2(cfg.g_ratio),
           "_N", cfg.N, "_", Dates.format(when, "yyyymmddTHHMMSS"))

"""
    fixed2(x) -> String

Two-decimal fixed formatting ("1.00", "1.75") without depending on `Printf`, which is not a
declared dependency of this project. Used only for run-folder names.
"""
function fixed2(x::Real)
    s = string(round(float(x); digits = 2))
    if occursin('.', s)
        intpart, frac = split(s, '.'; limit = 2)
        return string(intpart, '.', rpad(frac, 2, '0'))
    end
    return string(s, ".00")
end
