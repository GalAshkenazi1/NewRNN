# q2_v2.jl — Q2 v2: two measurement modes that share one eigenvalue path.
#
#   mode = :spectrum   full-ish Lyapunov spectrum on a gain grid  -> "#lambda > 0" count curve
#                      (like v1, but with k capped and reorth_every > 1 => ~9x cheaper)
#   mode = :mle        largest exponent only, located by BISECTION -> precise g*_MLE, many
#                      realizations (~250-470x cheaper per evaluation)
#
# BOTH modes always produce the full eigenvalue-count curve, g*_eig and g*_theory. That side is
# free: eigvals(g*W0) = g*eigvals(W0), so one eigendecomposition per realization answers every
# gain via count(|lambda| > 1/g).
#
# This file ADDS to q2.jl without modifying it (v1's resume path must stay byte-identical while
# the v1 sweep is running). Shared helpers are reused by `include`, and the few cfg-typed helpers
# get a Q2ConfigV2 method via multiple dispatch.
#
# !! STATUS: authored while the v1 sweep occupies the machine, so this file has NOT been run or
# !! even syntax-checked. Treat Phase-1 smoke testing as mandatory before trusting any output.

include(joinpath(@__DIR__, "..", "..", "v1", "src", "q2.jl"))   # reuse v1 helpers (v1 is frozen)

# =====================================================================================
# Configuration
# =====================================================================================

# v2 writes into v2/results/. Without this it would inherit v1's DEFAULT_OUTPUT_ROOT through the
# include above and silently contaminate the finished v1 study.
const V2_OUTPUT_ROOT = abspath(joinpath(@__DIR__, "..", "results"))

"""
    Q2ConfigV2(; kwargs...)

Configuration for a v2 sweep. `mode` selects which Lyapunov measurement is made; the eigenvalue
measurement is identical in both.
"""
Base.@kwdef struct Q2ConfigV2
    mode::Symbol              = :spectrum          # :spectrum | :mle
    alphas::Vector{Float64}   = copy(DEFAULT_ALPHAS)
    N::Int                    = DEFAULT_N
    n_realizations::Int       = 8                  # :spectrum; raise to 50-100 for :mle
    n_pilot::Int              = DEFAULT_N_PILOT

    # --- gain grids ---
    # Lyapunov grid (mode :spectrum only), as multiples of the per-alpha anchor.
    g_factors::Vector{Float64} = vcat([0.5, 0.7], collect(0.85:0.05:1.50), [1.7, 2.0, 2.5, 3.0])
    # Eigenvalue grid: dense because it is free.
    eigen_factor_lo::Float64  = 0.4
    eigen_factor_hi::Float64  = 3.0
    eigen_n_points::Int       = 400

    # --- Lyapunov cost knobs ---
    k_cap::Int                = 600    # :spectrum. Cost is linear in k; v1 used k=N=2000.
    mle_k::Int                = 8      # :mle. NOT 1: k=1 is a bandwidth-bound gemv that streams
                                       # all of W each step; k~8 is a small gemm, ~same wall time,
                                       # and gives a few extra exponents as a cross-check.
    reorth_every::Int         = 5      # amortizes QR + ormqr (~62% of per-step cost)
    warmup_T::Int             = DEFAULT_WARMUP_T
    align_T::Int              = DEFAULT_ALIGN_T
    acc_T::Int                = 2000   # :spectrum  (sign of a clearly positive exponent converges fast)
    mle_acc_T::Int            = 20_000 # :mle       (|MLE| ~ 1e-4 at the crossing; needs convergence)

    # --- bisection (mode :mle) ---
    bisect_probe_factors::Vector{Float64} = [0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6]
    bisect_max_extensions::Int = 5     # geometric widenings when the probes miss the crossing
    bisect_maxiter::Int       = 20
    bisect_rel_tol::Float64   = 1e-3   # bracket width as a fraction of g*_eig
    bisect_stop_at_noise::Bool = true  # stop once |MLE| < its own standard error

    # --- censoring / provenance ---
    # --- eigen-mass criterion ---
    # Fraction of eigenvalues required outside the unit circle. g*_eig (= 1/rho) is the p -> 0
    # limit and is decided by a SINGLE extreme eigenvalue (289x outlier factor at alpha=1);
    # the mass criterion depends on the bulk edge instead and is far more robust for heavy tails.
    eigenmass_p::Float64      = 0.01   # 1% of modes (20 of 2000)

    trunc_frac::Float64       = 0.8    # flag a cell when n_positive > trunc_frac * k
    retry_truncated::Bool     = true   # re-run a flagged cell at a larger k
    retry_k_factor::Float64   = 2.5

    # --- reproducibility / output ---
    master_seed::Int          = DEFAULT_MASTER_SEED
    output_root::String       = V2_OUTPUT_ROOT
    save_spectra::Bool        = true
    n_boot::Int               = 2000   # bootstrap resamples for robust CIs
end

lyap_k(cfg::Q2ConfigV2)  = cfg.mode === :mle ? min(cfg.mle_k, cfg.N) : min(cfg.k_cap, cfg.N)
acc_steps(cfg::Q2ConfigV2) = cfg.mode === :mle ? cfg.mle_acc_T : cfg.acc_T
total_T(cfg::Q2ConfigV2) = cfg.warmup_T + cfg.align_T + acc_steps(cfg)

function validate(cfg::Q2ConfigV2)
    cfg.mode in (:spectrum, :mle) ||
        throw(ArgumentError("mode must be :spectrum or :mle, got :$(cfg.mode)"))
    cfg.N > 1 || throw(ArgumentError("N must be > 1"))
    all(a -> 0 < a <= 2, cfg.alphas) || throw(ArgumentError("alphas must lie in (0, 2]"))
    cfg.n_realizations >= 1 || throw(ArgumentError("n_realizations must be >= 1"))
    cfg.k_cap >= 1 && cfg.mle_k >= 1 || throw(ArgumentError("k must be >= 1"))
    cfg.reorth_every >= 1 || throw(ArgumentError("reorth_every must be >= 1"))
    cfg.eigen_n_points >= 2 || throw(ArgumentError("eigen_n_points must be >= 2"))
    cfg.eigen_factor_lo < cfg.eigen_factor_hi || throw(ArgumentError("eigen_factor_lo must be < hi"))
    acc_steps(cfg) >= 100 || throw(ArgumentError("acc_T must be >= 100"))
    cfg.mode === :spectrum && isempty(cfg.g_factors) &&
        throw(ArgumentError("g_factors must not be empty in :spectrum mode"))
    return cfg
end

to_dict(cfg::Q2ConfigV2) =
    Dict{String,Any}(String(f) => getfield(cfg, f) for f in fieldnames(Q2ConfigV2))

# cfg-typed helpers, provided for Q2ConfigV2 by dispatch (bodies identical to the v1 ones)
"""
    unit_seed(cfg, alpha, realization) -> Int

Seed for one unit, derived independently of how many realizations the run contains.

Deliberately NOT drawn from a sequential RNG stream: such a stream re-partitions whenever
`n_realizations` changes, which would alter every seed and make an extended run a different
dataset. Hashing `(master_seed, alpha, realization)` keeps realization `r`'s network fixed
forever, so a 120-realization run can later be extended to 200 with the first 120 still valid.
"""
unit_seed(cfg, alpha::Real, realization::Integer) =
    Int(hash((cfg.master_seed, Float64(alpha), Int(realization))) % typemax(Int32))

function draw_W0(cfg::Q2ConfigV2, alpha::Float64, seed::Integer)
    Random.seed!(seed)
    return RNN(cfg.N, 1.0, make_symmetric_stable_sampler(alpha), tanh)
end

function pilot_anchor(cfg::Q2ConfigV2, alpha::Float64)
    rhos = Float64[]
    for p in 1:cfg.n_pilot
        rnn = draw_W0(cfg, alpha, hash((cfg.master_seed, alpha, :pilot, p)) % typemax(Int32))
        push!(rhos, spectral_radius(rnn.W))
    end
    return 1 / mean(rhos), rhos
end

gain_grid(cfg::Q2ConfigV2, g_anchor::Real) = sort(g_anchor .* cfg.g_factors)

"""
    eigen_gain_grid(cfg, g_anchor) -> Vector{Float64}

The dense gain grid for the (free) eigenvalue-count curve — log-spaced so it resolves the
transition region without wasting points at high gain.
"""
eigen_gain_grid(cfg::Q2ConfigV2, g_anchor::Real) =
    g_anchor .* exp.(range(log(cfg.eigen_factor_lo), log(cfg.eigen_factor_hi);
                           length = cfg.eigen_n_points))

"""
    g_star_eigenmass_of(abs_evs, p) -> Float64

Critical gain under the **eigen-mass** criterion: the gain at which a fraction `p` of the Jacobian
eigenvalues sit outside the unit circle.

Because `eigvals(g*W0) = g*eigvals(W0)`, a fraction `p` is outside once `g > 1/quantile(|lambda|, 1-p)`.
`p = 0` gives `quantile(., 1) = maximum`, i.e. exactly `1/rho` — so the first-crossing criterion
`g*_eig` is the `p -> 0` limit of this one. Unlike `1/rho`, which is set by a single extreme
eigenvalue, this depends on the bulk edge and is far more robust for heavy tails.
"""
g_star_eigenmass_of(abs_evs::AbstractVector{<:Real}, p::Real) =
    1 / quantile(abs_evs, 1 - p)

# =====================================================================================
# Lyapunov measurement
# =====================================================================================

"""
    lyap_at(cfg, rnn, g; k, acc_T, diagnostics=false)

Rescale the same W0 to gain `g` (`set_gain!`, no redraw), perturb off the fixed point, and return
the Lyapunov spectrum. With `diagnostics=true` also returns the running estimates used to gauge
convergence.
"""
function lyap_at(cfg::Q2ConfigV2, rnn, g::Float64;
                 k::Int = lyap_k(cfg), acc_T::Int = acc_steps(cfg),
                 diagnostics::Bool = false)
    set_gain!(rnn, g)
    reset_state!(rnn)
    rnn.state .= DEFAULT_STATE_INIT_SCALE .* randn(cfg.N)
    T = cfg.warmup_T + cfg.align_T + acc_T
    if diagnostics
        return extract_lyapunov_spectrum(rnn, T, cfg.warmup_T, Quenched();
                                         k = k, align_T = cfg.align_T,
                                         reorth_every = cfg.reorth_every,
                                         return_diagnostics = true,
                                         record_every = max(div(acc_T, 20), 1),
                                         n_running = 1)
    end
    return extract_lyapunov_spectrum(rnn, T, cfg.warmup_T, Quenched();
                                     k = k, align_T = cfg.align_T,
                                     reorth_every = cfg.reorth_every)
end

"""
    mle_with_se(cfg, rnn, g) -> (mle, se)

Largest Lyapunov exponent at gain `g`, with a convergence-based standard error.

`se` is the spread of the running estimate over the final half of the accumulation. It is a
*convergence* proxy, not a sampling SE — but it is the right scale for deciding when bisection can
no longer resolve the sign of an exponent whose magnitude is ~1e-4.
"""
function mle_with_se(cfg::Q2ConfigV2, rnn, g::Float64)
    res = lyap_at(cfg, rnn, g; k = lyap_k(cfg), acc_T = acc_steps(cfg), diagnostics = true)
    mle = res.spectrum[1]
    vals = [v[1] for v in res.running.vals]
    se = if length(vals) >= 4
        tail = vals[max(1, div(length(vals), 2)):end]
        length(tail) >= 2 ? std(tail) : NaN
    else
        NaN
    end
    return mle, se
end

# =====================================================================================
# Mode :mle — bisection for the MLE zero crossing
# =====================================================================================

"""
    find_g_mle(cfg, rnn, g_star_eig) -> (g_mle, info::Dict)

Locate the gain where the largest Lyapunov exponent crosses zero.

Coarse probes first establish a bracket `[lo, hi]` with `MLE(lo) <= 0 < MLE(hi)`; bisection then
halves it, so ~15 evaluations narrow it by ~32000x. This removes the grid-resolution error of the
v1 approach, where the dense grid spacing (~0.035 in raw gain at alpha=2) was *larger* than
several of the measured deltas.

Stops when the bracket is below `bisect_rel_tol * g_star_eig`, or (if `bisect_stop_at_noise`) as
soon as |MLE| at the midpoint falls below its own standard error — past that point bisection is
chasing convergence noise rather than signal.
"""
function find_g_mle(cfg::Q2ConfigV2, rnn, g_star_eig::Float64)
    probes = sort(g_star_eig .* cfg.bisect_probe_factors)
    pm = Float64[]; ps = Float64[]
    for g in probes
        m, s = mle_with_se(cfg, rnn, g)
        push!(pm, m); push!(ps, s)
    end

    # The probe window is anchored on g*_eig = 1/rho, and rho is set by a SINGLE extreme
    # eigenvalue (289x outlier factor at alpha=1). On an outlier draw g*_eig sits far below the
    # true crossing, which then falls above the top probe and the unit returns NaN. Those are
    # exactly the large-ratio units, so dropping them biases the median ratio DOWNWARD -- the
    # headline Q2 number. Widen the window geometrically rather than giving up; only the units
    # that need it (~12% in the first batch) pay for the extra evaluations.
    n_ext = 0
    while n_ext < cfg.bisect_max_extensions && all(<=(0), pm)
        g = 2 * probes[end]                     # crossing is above the ceiling
        m, s = mle_with_se(cfg, rnn, g)
        push!(probes, g); push!(pm, m); push!(ps, s)
        n_ext += 1
    end
    while n_ext < cfg.bisect_max_extensions && pm[1] > 0
        g = probes[1] / 2                       # crossing is below the floor
        m, s = mle_with_se(cfg, rnn, g)
        pushfirst!(probes, g); pushfirst!(pm, m); pushfirst!(ps, s)
        n_ext += 1
    end

    # Count every sign change, not just the first. MLE(g) is non-monotonic in ~57% of
    # heavy-tailed units (periodic windows: 7/8 of units at alpha=1, 0/8 at alpha=2), which
    # breaks the single-crossing assumption bisection relies on. We still take the FIRST
    # bracketing interval (v1's convention) but flag the unit so it can be audited.
    n_up   = count(i -> pm[i] <= 0 < pm[i + 1], 1:(length(probes) - 1))
    n_down = count(i -> pm[i] > 0 >= pm[i + 1], 1:(length(probes) - 1))
    not_mono = (n_up > 1) || (n_down > 0)

    lo = hi = NaN
    for i in 1:(length(probes) - 1)
        if pm[i] <= 0 < pm[i + 1]
            lo, hi = probes[i], probes[i + 1]   # FIRST crossing is the primary definition
            break
        end
    end
    info = Dict{String,Any}("probe_gains" => probes, "probe_mles" => pm, "probe_ses" => ps,
                            "n_up" => n_up, "n_down" => n_down,
                            "n_sign_changes" => n_up + n_down, "not_mono" => not_mono,
                            "n_extensions" => n_ext)
    if isnan(lo)
        info["status"] = all(<=(0), pm) ? "no_crossing_below_hi" : "no_bracket"
        return NaN, info
    end

    iters = 0; se_last = NaN; stopped = "tol"
    while iters < cfg.bisect_maxiter && (hi - lo) > cfg.bisect_rel_tol * g_star_eig
        mid = (lo + hi) / 2
        m, s = mle_with_se(cfg, rnn, mid)
        se_last = s
        if cfg.bisect_stop_at_noise && isfinite(s) && abs(m) < s
            lo = hi = mid              # crossing is inside the noise band around mid
            stopped = "noise"
            iters += 1
            break
        end
        m < 0 ? (lo = mid) : (hi = mid)
        iters += 1
    end

    info["status"] = "ok"; info["iters"] = iters; info["bracket"] = [lo, hi]
    info["se"] = se_last; info["stopped_by"] = stopped
    return (lo + hi) / 2, info
end

# =====================================================================================
# One unit = one (alpha, realization)
# =====================================================================================

"""
    run_unit(cfg, alpha, r, seed, g_lyap, g_eig_grid) -> (rows, unit, spectra)

Draw W0, measure the (free) eigenvalue curve on the dense grid, then do the mode's Lyapunov work.
`rows` are per-gain Lyapunov rows (empty in :mle mode); `unit` is the per-realization record.
"""
function run_unit(cfg::Q2ConfigV2, alpha::Float64, r::Int, seed::Integer,
                  g_lyap::Vector{Float64}, g_eig_grid::Vector{Float64})
    rnn = draw_W0(cfg, alpha, seed)
    evs = eigvals(Matrix(rnn.W))
    abs_evs = abs.(evs)
    rho = maximum(abs_evs)
    g_star_eig = 1 / rho
    # Eigen-mass criterion: gain at which a fraction eigenmass_p of modes sit outside the unit
    # circle. Free — same eigendecomposition. p -> 0 reduces exactly to 1/rho.
    g_star_eigenmass = g_star_eigenmass_of(abs_evs, cfg.eigenmass_p)

    # --- free eigenvalue curve (identical in both modes) ---
    eig_rows = [(; alpha, realization = r, g, n_eig_outside = n_eig_outside(abs_evs, g))
                for g in g_eig_grid]

    rows = NamedTuple[]
    spectra = Dict{String,Any}()
    g_mle = NaN
    minfo = Dict{String,Any}()

    if cfg.mode === :spectrum
        for g in g_lyap
            k = lyap_k(cfg)
            spec = lyap_at(cfg, rnn, g; k = k)
            npos = count(>(0), spec)
            truncated = npos > cfg.trunc_frac * k
            if truncated && cfg.retry_truncated         # censored count -> redo with more modes
                k = min(cfg.N, ceil(Int, k * cfg.retry_k_factor))
                spec = lyap_at(cfg, rnn, g; k = k)
                npos = count(>(0), spec)
                truncated = npos > cfg.trunc_frac * k
            end
            # D_KY is only defined if the cumulative sum turns negative within the k we computed
            cs = cumsum(sort(collect(spec); rev = true))
            dky_valid = any(<(0), cs)
            push!(rows, (; alpha, realization = r, seed, rho_W0 = rho, g_star_eig, g,
                         k, n_lyap_positive = npos, truncated, dky_valid,
                         n_eig_outside = n_eig_outside(abs_evs, g),
                         mle = spec[1], ks_entropy = compute_ks_entropy(spec),
                         d_ky = dky_valid ? compute_lyapunov_dimension(collect(spec)) : NaN))
            cfg.save_spectra && (spectra[string(round(g; digits = 8))] = collect(spec))
        end
    else   # :mle
        g_mle, minfo = find_g_mle(cfg, rnn, g_star_eig)
    end

    unit = (; alpha, realization = r, seed, rho_W0 = rho,
            g_star_eig, g_star_eigenmass, eigenmass_p = cfg.eigenmass_p,
            g_star_mle = g_mle,
            delta = g_mle - g_star_eig, ratio = g_mle / g_star_eig,
            delta_mass = g_mle - g_star_eigenmass, ratio_mass = g_mle / g_star_eigenmass,
            not_mono = get(minfo, "not_mono", false),
            n_sign_changes = get(minfo, "n_sign_changes", 0),
            mle_se = get(minfo, "se", NaN),
            bisect_iters = get(minfo, "iters", -1),
            n_extensions = get(minfo, "n_extensions", 0),
            bisect_status = get(minfo, "status", "n/a"),
            stopped_by = get(minfo, "stopped_by", "n/a"))
    return rows, unit, eig_rows, spectra, abs_evs, minfo
end

# =====================================================================================
# Robust statistics (heavy-tailed rho => the mean is the wrong summary)
# =====================================================================================

_finite(v) = [x for x in v if x isa Real && isfinite(x)]

"""
    bootstrap_ci(v; n_boot, q, rng) -> (lo, hi)

Percentile bootstrap CI for the MEDIAN. Used instead of mean +/- SEM because rho(W0) is
outlier-driven for alpha < 2, which is exactly where the mean is dominated by single draws.
"""
function bootstrap_ci(v; n_boot::Int = 2000, q::Tuple{Float64,Float64} = (0.025, 0.975),
                      rng::AbstractRNG = Xoshiro(20261026))
    f = _finite(v)
    length(f) < 2 && return (NaN, NaN)
    n = length(f)
    stats = [median(f[rand(rng, 1:n, n)]) for _ in 1:n_boot]
    return (quantile(stats, q[1]), quantile(stats, q[2]))
end

_med(v) = (f = _finite(v); isempty(f) ? NaN : median(f))

"""
    robust_delta(units, cfg) -> DataFrame

delta(alpha) and ratio(alpha) as MEDIAN + bootstrap CI over realization-level values, alongside
the mean/SEM for comparison with v1.
"""
function robust_delta(units::DataFrame, cfg::Q2ConfigV2)
    rows = NamedTuple[]
    for grp in groupby(units, :alpha)
        dlo, dhi = bootstrap_ci(grp.delta; n_boot = cfg.n_boot)
        rlo, rhi = bootstrap_ci(grp.ratio; n_boot = cfg.n_boot)
        push!(rows, (; alpha = first(grp.alpha), n = nrow(grp),
                     delta_median = _med(grp.delta), delta_ci_lo = dlo, delta_ci_hi = dhi,
                     delta_mean = _mn(grp.delta), delta_sem = _sem(grp.delta),
                     ratio_median = _med(grp.ratio), ratio_ci_lo = rlo, ratio_ci_hi = rhi,
                     g_star_eig_median = _med(grp.g_star_eig),
                     g_star_mle_median = _med(grp.g_star_mle)))
    end
    return sort(DataFrame(rows), :alpha)
end

"""
    count_ratio(counts) -> DataFrame

n_lyap_positive / n_eig_outside at matched gain — a lower-variance comparator than the gain-based
delta, because it never divides by an outlier-driven rho. (:spectrum mode only.)
"""
function count_ratio(counts::DataFrame)
    df = counts[counts.n_eig_outside .> 0, :]
    df = transform(df, [:n_lyap_positive, :n_eig_outside] =>
                       ByRow((a, b) -> a / b) => :chaotic_fraction)
    rows = NamedTuple[]
    for grp in groupby(df, [:alpha, :g])
        push!(rows, (; alpha = first(grp.alpha), g = first(grp.g),
                     chaotic_fraction_median = _med(grp.chaotic_fraction),
                     chaotic_fraction_mean = _mn(grp.chaotic_fraction), n = nrow(grp)))
    end
    return sort(DataFrame(rows), [:alpha, :g])
end

# =====================================================================================
# Sweep
# =====================================================================================

"""
    run_sweep_v2(cfg; resume_dir=nothing) -> NamedTuple

Threaded over (alpha, realization) units, crash-resilient via an atomic state file, appending per
unit. Output schema is deliberately DIFFERENT from v1 (`units.csv`, `eigen_curve.csv`) so the two
datasets can never be mixed by accident.
"""
function run_sweep_v2(cfg::Q2ConfigV2; resume_dir::Union{String,Nothing} = nothing)
    validate(cfg)
    tag = cfg.mode === :mle ? "mle" : "spectrum"
    outdir = resume_dir === nothing ?
        joinpath(cfg.output_root, "q2v2_$(tag)_" * Dates.format(now(), "yyyymmddTHHMMSS")) :
        resume_dir
    mkpath(outdir)
    cfg.save_spectra && mkpath(joinpath(outdir, "spectra"))

    counts_path = joinpath(outdir, "counts.csv")
    units_path  = joinpath(outdir, "units.csv")
    eigen_path  = joinpath(outdir, "eigen_curve.csv")
    state_path  = joinpath(outdir, "state.json")
    state = isfile(state_path) ? JSON.parsefile(state_path) : Dict{String,Any}()

    grids = Dict{String,Vector{Float64}}(); eig_grids = Dict{String,Vector{Float64}}()
    anchors = Dict{String,Any}()
    for a in cfg.alphas
        key = string(a)
        if haskey(state, "anchor_$key")
            ga = state["anchor_$key"]
        else
            ga, rhos = pilot_anchor(cfg, a)
            state["anchor_$key"] = ga
            anchors[key] = Dict("g_anchor" => ga, "pilot_rhos" => rhos)
        end
        grids[key] = gain_grid(cfg, ga)
        eig_grids[key] = collect(eigen_gain_grid(cfg, ga))
    end

    prov = Dict{String,Any}(
        "git_sha" => (try readchomp(Cmd(`git rev-parse HEAD`; dir = dirname(@__DIR__))) catch; "unknown" end),
        "julia_version" => string(VERSION), "hostname" => gethostname(),
        "nthreads" => Threads.nthreads(), "started_at" => string(now()))
    _atomic_write_json(joinpath(outdir, "config.json"),
        Dict("config" => to_dict(cfg), "provenance" => prov, "version" => "v2",
             "gain_grids" => grids, "anchors" => anchors,
             "lyap_k" => lyap_k(cfg), "acc_T" => acc_steps(cfg), "total_T" => total_T(cfg)))

    # Seeds are derived per (alpha, realization) rather than from one sequential stream — see
    # unit_seed. A stream re-partitions when n_realizations changes, silently altering every seed.

    # Realization-major order: all alphas get realization 1, then all get realization 2, ...
    # Alpha-major ordering would hand each thread a contiguous block of ONE alpha, so stopping the
    # run early (or at a deadline) would leave some alphas complete and others barely started.
    # This way an interrupted run still has even coverage across alphas.
    units = [(a, r) for r in 1:cfg.n_realizations for a in cfg.alphas]
    lk = ReentrantLock()
    done = Threads.Atomic{Int}(0)
    t_start = time()

    Threads.@threads for ui in eachindex(units)
        a, r = units[ui]
        akey = string(a)
        ukey = "$(akey)|$(r)"
        if haskey(state, ukey)        # already finished (resume)
            Threads.atomic_add!(done, 1)
            continue
        end
        t0 = time()
        try
            rows, unit, eig_rows, spectra, abs_evs, minfo =
                run_unit(cfg, a, r, unit_seed(cfg, a, r), grids[akey], eig_grids[akey])

            # Assemble the spectra matrix BEFORE taking the lock, so nothing fallible runs
            # between the CSV appends and marking the unit done. (Previously a failure here left
            # rows appended but the unit unmarked, so --resume duplicated them.)
            # The truncation retry can change k between gains, so spectra have DIFFERENT lengths;
            # pad to the longest with NaN and record the valid length per gain.
            spec_payload = nothing
            if cfg.save_spectra && !isempty(spectra)
                ks = sort(collect(keys(spectra)); by = x -> parse(Float64, x))
                lens = [length(spectra[kk]) for kk in ks]
                mat = fill(NaN, maximum(lens), length(ks))
                for (j, kk) in enumerate(ks)
                    v = spectra[kk]
                    mat[1:length(v), j] = v
                end
                spec_payload = Dict("gains" => parse.(Float64, ks), "spectra" => mat,
                                    "k_per_gain" => lens)
            end

            lock(lk) do
                isempty(rows) || CSV.write(counts_path, DataFrame(rows); append = isfile(counts_path))
                CSV.write(units_path, DataFrame([unit]); append = isfile(units_path))
                CSV.write(eigen_path, DataFrame(eig_rows); append = isfile(eigen_path))
                if cfg.save_spectra
                    npzwrite(joinpath(outdir, "spectra", "abseigs_a$(akey)_r$(r).npz"),
                             Dict("abs_eigs" => abs_evs))
                    # Probe curve: the only record of WHY a unit was flagged not_mono.
                    if haskey(minfo, "probe_gains")
                        mkpath(joinpath(outdir, "probes"))
                        npzwrite(joinpath(outdir, "probes", "probe_a$(akey)_r$(r).npz"),
                                 Dict("probe_gains" => Float64.(minfo["probe_gains"]),
                                      "probe_mles"  => Float64.(minfo["probe_mles"]),
                                      "probe_ses"   => Float64.(minfo["probe_ses"])))
                    end
                    spec_payload === nothing ||
                        npzwrite(joinpath(outdir, "spectra", "lyap_a$(akey)_r$(r).npz"), spec_payload)
                end
                state[ukey] = Dict("status" => "done", "elapsed_s" => time() - t0)
                _atomic_write_json(state_path, state)
            end
            n = Threads.atomic_add!(done, 1) + 1
            el = time() - t_start
            @info "q2v2 progress" unit = "$n/$(length(units))" alpha = a realization = r mode = cfg.mode g_star_mle = round(unit.g_star_mle; digits = 5) eta_h = round(el / n * (length(units) - n) / 3600; digits = 2)
        catch e
            lock(lk) do
                state["err|$ukey"] = sprint(showerror, e)
                _atomic_write_json(state_path, state)
            end
            @warn "unit failed" alpha = a realization = r exception = e
        end
    end

    unitdf  = isfile(units_path)  ? CSV.read(units_path, DataFrame)  : DataFrame()
    countdf = isfile(counts_path) ? CSV.read(counts_path, DataFrame) : DataFrame()
    delta   = isempty(unitdf) ? DataFrame() : robust_delta(unitdf, cfg)
    isempty(delta)   || CSV.write(joinpath(outdir, "delta_by_alpha.csv"), delta)
    if !isempty(countdf)
        CSV.write(joinpath(outdir, "count_ratio.csv"), count_ratio(countdf))
        CSV.write(joinpath(outdir, "summary.csv"), build_summary(countdf))
    end
    return (; outdir, units = unitdf, counts = countdf, delta, config = cfg)
end
