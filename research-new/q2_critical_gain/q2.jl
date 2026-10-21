# q2.jl — Q2: MLE-based vs eigenvalue-based critical gain.
#
# Two candidate definitions of the "critical gain", describing two different transitions:
#   * eigenvalue / fixed-point instability — first eigenvalue of the Jacobian at x = 0 leaving the
#     unit circle. For x_{t+1} = tanh(Wx) that Jacobian IS W = g*W0, so g*_eig = 1 / rho(W0).
#   * MLE / onset of chaos — largest Lyapunov exponent crossing 0.
#
# For each alpha we sweep raw gain g and record, per realization:
#   n_eig_outside   = #{ |lambda(g*W0)| > 1 }      (free: eigvals(W0) once, then scale)
#   n_lyap_positive = #{ lambda_Lyapunov > 0 }     (the expensive part: full spectrum, k = N)
#
# EDIT THE CONSTANTS BELOW to change the experiment.

using LinearAlgebra, Statistics, Random, Dates
using DataFrames, CSV, JSON, NPZ
using HeavyRNN

# ===== Model / sweep =====
# NOTE: alpha = 2 must come from the SYMMETRIC STABLE sampler, not make_gaussian_sampler.
# The stable sampler has Var = 2*sigma^2 (so rho(W0)|_{g=1} = sqrt(2) at alpha=2), while the
# Gaussian sampler has Var = sigma^2 (rho = 1). They differ by exactly sqrt(2); mixing them would
# put a discontinuity at the endpoint of the alpha sweep.
const DEFAULT_ALPHAS = [1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]
const DEFAULT_N              = 2000
const DEFAULT_N_REALIZATIONS = 8
const DEFAULT_N_PILOT        = 3     # pilot W0 draws used to place the per-alpha gain grid

# Gain grid, as multiples of the per-alpha anchor g_anchor = 1/mean(rho(W0)):
# coarse below, dense through the transition region, coarse above.
const DEFAULT_G_FACTORS = vcat([0.5, 0.6, 0.7], collect(0.80:0.05:1.60),
                               [1.7, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0])

# ===== Simulation / Lyapunov =====
const DEFAULT_WARMUP_T         = 500    # state-only burn-in
const DEFAULT_ALIGN_T          = 200    # Q-alignment steps, not accumulated (LYAP-1)
const DEFAULT_ACC_T            = 2000   # accumulation steps
const DEFAULT_STATE_INIT_SCALE = 0.1    # x = 0 is a tanh fixed point; must perturb
const DEFAULT_LYAP_K           = 0      # 0 ⇒ k = N (full spectrum; required to count all positives)

# ===== Reproducibility / output =====
const DEFAULT_MASTER_SEED = 20_261_021
const DEFAULT_OUTPUT_ROOT = abspath(joinpath(@__DIR__, "results"))   # research-new/q2_critical_gain/results/
const DEFAULT_SAVE_SPECTRA = true       # full spectra make the long run re-analysable

"""
    Q2Config(; kwargs...)

Configuration for one Q2 sweep. Field defaults come from the `DEFAULT_*` constants above.
"""
Base.@kwdef struct Q2Config
    alphas::Vector{Float64}   = copy(DEFAULT_ALPHAS)
    N::Int                    = DEFAULT_N
    n_realizations::Int       = DEFAULT_N_REALIZATIONS
    n_pilot::Int              = DEFAULT_N_PILOT
    g_factors::Vector{Float64} = copy(DEFAULT_G_FACTORS)
    warmup_T::Int             = DEFAULT_WARMUP_T
    align_T::Int              = DEFAULT_ALIGN_T
    acc_T::Int                = DEFAULT_ACC_T
    state_init_scale::Float64 = DEFAULT_STATE_INIT_SCALE
    lyap_k::Int               = DEFAULT_LYAP_K
    master_seed::Int          = DEFAULT_MASTER_SEED
    output_root::String       = DEFAULT_OUTPUT_ROOT
    save_spectra::Bool        = DEFAULT_SAVE_SPECTRA
end

lyap_k(cfg::Q2Config) = cfg.lyap_k <= 0 ? cfg.N : min(cfg.lyap_k, cfg.N)
total_T(cfg::Q2Config) = cfg.warmup_T + cfg.align_T + cfg.acc_T

function validate(cfg::Q2Config)
    cfg.N > 1 || throw(ArgumentError("N must be > 1"))
    all(a -> 0 < a <= 2, cfg.alphas) || throw(ArgumentError("alphas must lie in (0, 2]"))
    cfg.n_realizations >= 1 || throw(ArgumentError("n_realizations must be >= 1"))
    cfg.n_pilot >= 1 || throw(ArgumentError("n_pilot must be >= 1"))
    isempty(cfg.g_factors) && throw(ArgumentError("g_factors must not be empty"))
    all(>(0), cfg.g_factors) || throw(ArgumentError("g_factors must be positive"))
    cfg.acc_T >= 100 || throw(ArgumentError("acc_T must be >= 100 for a usable spectrum"))
    cfg.state_init_scale > 0 || throw(ArgumentError("state_init_scale must be > 0"))
    return cfg
end

to_dict(cfg::Q2Config) = Dict{String,Any}(String(f) => getfield(cfg, f) for f in fieldnames(Q2Config))

# =====================================================================================
# Core quantities
# =====================================================================================

"""
    spectral_radius(W) -> Float64

rho(W) = max |eigenvalue|. For the discrete map the fixed point x = 0 is linearly stable while
rho(g*W0) < 1, so g*_eig = 1/rho(W0).
"""
spectral_radius(W::AbstractMatrix) = maximum(abs, eigvals(Matrix(W)))

"""
    n_eig_outside(abs_evs, g) -> Int

Number of Jacobian eigenvalues outside the unit circle at gain `g`, given |eigvals(W0)|.
Uses eigvals(g*W0) = g*eigvals(W0), so the whole gain sweep is free after one eigendecomposition.
"""
n_eig_outside(abs_evs::AbstractVector{<:Real}, g::Real) = count(>(1 / g), abs_evs)

"""
    draw_W0(cfg, alpha, seed) -> rnn

Draw one realization's unit-scale W0 (gain 1) with the symmetric alpha-stable sampler. Re-seeding
with the same `seed` reproduces the same W0, which is what makes resume cheap.
"""
function draw_W0(cfg::Q2Config, alpha::Float64, seed::Integer)
    Random.seed!(seed)
    return RNN(cfg.N, 1.0, make_symmetric_stable_sampler(alpha), tanh)
end

"""
    lyap_at_gain!(cfg, rnn, g) -> spectrum

Rescale the SAME W0 to gain `g` (`set_gain!`, no redraw), perturb off the fixed point, and return
the full Lyapunov spectrum (per iteration, sorted descending).
"""
function lyap_at_gain!(cfg::Q2Config, rnn, g::Float64)
    set_gain!(rnn, g)
    reset_state!(rnn)
    rnn.state .= cfg.state_init_scale .* randn(cfg.N)
    return extract_lyapunov_spectrum(rnn, total_T(cfg), cfg.warmup_T, Quenched();
                                     k = lyap_k(cfg), align_T = cfg.align_T)
end

"""
    interp_zero_crossing(gs, ys) -> Float64

First gain at which `ys` crosses from <= 0 to > 0, linearly interpolated between grid points
(so the estimate is not limited by grid resolution). `NaN` if the grid never brackets a crossing.
"""
function interp_zero_crossing(gs::AbstractVector, ys::AbstractVector)
    for i in 1:(length(gs) - 1)
        y1, y2 = ys[i], ys[i + 1]
        (isfinite(y1) && isfinite(y2)) || continue
        if y1 <= 0 < y2
            return gs[i] + (0 - y1) * (gs[i + 1] - gs[i]) / (y2 - y1)
        end
    end
    return NaN
end

"""
    pilot_anchor(cfg, alpha) -> (g_anchor, rhos)

Place the per-alpha gain grid: draw `n_pilot` W0 and return `1/mean(rho)`, the mean eigenvalue
transition. The grid itself is `g_anchor .* cfg.g_factors`, shared by every realization of this
alpha so the counts can be averaged at each raw gain.
"""
function pilot_anchor(cfg::Q2Config, alpha::Float64)
    rhos = Float64[]
    for p in 1:cfg.n_pilot
        rnn = draw_W0(cfg, alpha, hash((cfg.master_seed, alpha, :pilot, p)) % typemax(Int32))
        push!(rhos, spectral_radius(rnn.W))
    end
    return 1 / mean(rhos), rhos
end

gain_grid(cfg::Q2Config, g_anchor::Real) = sort(g_anchor .* cfg.g_factors)

# =====================================================================================
# Sweep
# =====================================================================================

const COUNTS_COLS = (:alpha, :realization, :seed, :rho_W0, :g_star_eig, :g, :g_over_gstar_eig,
                     :n_lyap_positive, :n_eig_outside, :mle, :ks_entropy, :d_ky)

_atomic_write_json(path, data) = begin
    tmp = path * ".tmp"
    open(tmp, "w") do io; JSON.print(io, data, 2); end
    mv(tmp, path; force = true)
end

"""
    run_sweep(cfg; resume_dir=nothing) -> NamedTuple

Run the full sweep. Work unit = one (alpha, realization): it draws W0 once, walks the whole gain
grid on that same W0, and appends a row per gain. Threaded over work units, crash-resilient via a
state file keyed per (alpha, realization, gain) so a restart skips finished gains.
"""
function run_sweep(cfg::Q2Config; resume_dir::Union{String,Nothing} = nothing)
    validate(cfg)
    outdir = resume_dir === nothing ?
        joinpath(cfg.output_root, "q2_" * Dates.format(now(), "yyyymmddTHHMMSS")) : resume_dir
    mkpath(outdir)
    cfg.save_spectra && mkpath(joinpath(outdir, "spectra"))

    counts_path = joinpath(outdir, "counts.csv")
    state_path  = joinpath(outdir, "state.json")
    state = isfile(state_path) ? JSON.parsefile(state_path) : Dict{String,Any}()

    # Per-alpha gain grids (from the pilot draws), plus the theoretical reference gain.
    grids = Dict{String,Vector{Float64}}()
    anchors = Dict{String,Any}()
    for a in cfg.alphas
        key = string(a)
        if haskey(state, "grid_$key")
            grids[key] = Float64.(state["grid_$key"])
        else
            g_anchor, rhos = pilot_anchor(cfg, a)
            grids[key] = gain_grid(cfg, g_anchor)
            state["grid_$key"] = grids[key]
            anchors[key] = Dict("g_anchor" => g_anchor, "pilot_rhos" => rhos)
        end
    end

    prov = Dict{String,Any}(
        "git_sha" => (try readchomp(Cmd(`git rev-parse HEAD`; dir = dirname(@__DIR__))) catch; "unknown" end),
        "julia_version" => string(VERSION), "hostname" => gethostname(),
        "nthreads" => Threads.nthreads(), "started_at" => string(now()))
    _atomic_write_json(joinpath(outdir, "config.json"),
        Dict("config" => to_dict(cfg), "provenance" => prov,
             "gain_grids" => grids, "anchors" => anchors,
             "total_T" => total_T(cfg), "lyap_k" => lyap_k(cfg)))

    # Pre-generate every realization seed before any seeding happens.
    seed_rng = Xoshiro(cfg.master_seed)
    seeds = Dict(string(a) => rand(seed_rng, 1:typemax(Int32), cfg.n_realizations) for a in cfg.alphas)

    units = [(a, r) for a in cfg.alphas for r in 1:cfg.n_realizations]
    lk = ReentrantLock()
    done_cells = Threads.Atomic{Int}(0)
    total_cells = length(units) * length(cfg.g_factors)
    t_start = time()

    Threads.@threads for ui in eachindex(units)
        a, r = units[ui]
        akey = string(a)
        gs = grids[akey]
        seed = seeds[akey][r]
        cellkey(g) = "$(akey)|$(r)|$(round(g; digits = 8))"

        pending = [g for g in gs if !haskey(state, cellkey(g))]
        if isempty(pending)
            Threads.atomic_add!(done_cells, length(gs))
            continue
        end

        try
            rnn = draw_W0(cfg, a, seed)
            abs_evs = abs.(eigvals(Matrix(rnn.W)))
            rho = maximum(abs_evs)
            g_star_eig = 1 / rho

            if cfg.save_spectra
                evs = eigvals(Matrix(rnn.W))
                npzwrite(joinpath(outdir, "spectra", "eigs_a$(akey)_r$(r).npz"),
                         Dict("re" => real.(evs), "im" => imag.(evs)))
            end

            spectra = Dict{String,Any}()
            for g in gs
                haskey(state, cellkey(g)) && continue
                t0 = time()
                spec = lyap_at_gain!(cfg, rnn, g)
                row = (; alpha = a, realization = r, seed = seed, rho_W0 = rho,
                       g_star_eig = g_star_eig, g = g, g_over_gstar_eig = g / g_star_eig,
                       n_lyap_positive = count(>(0), spec),
                       n_eig_outside = n_eig_outside(abs_evs, g),
                       mle = spec[1], ks_entropy = compute_ks_entropy(spec),
                       d_ky = compute_lyapunov_dimension(collect(spec)))
                cfg.save_spectra && (spectra[string(round(g; digits = 8))] = collect(spec))

                lock(lk) do
                    CSV.write(counts_path, DataFrame([row]); append = isfile(counts_path))
                    state[cellkey(g)] = Dict("status" => "done", "elapsed_s" => time() - t0)
                    _atomic_write_json(state_path, state)
                end
                n = Threads.atomic_add!(done_cells, 1) + 1
                el = time() - t_start
                @info "q2 progress" cell = "$n/$total_cells" alpha = a realization = r g = round(g; digits = 4) mle = round(spec[1]; digits = 4) n_pos = count(>(0), spec) eta_h = round(el / n * (total_cells - n) / 3600; digits = 2)
            end

            if cfg.save_spectra && !isempty(spectra)
                ks = sort(collect(keys(spectra)); by = x -> parse(Float64, x))
                npzwrite(joinpath(outdir, "spectra", "lyap_a$(akey)_r$(r).npz"),
                         Dict("gains" => parse.(Float64, ks),
                              "spectra" => reduce(hcat, [spectra[k] for k in ks])))
            end
        catch e
            lock(lk) do
                state["err|$(akey)|$(r)"] = sprint(showerror, e)
                _atomic_write_json(state_path, state)
            end
            @warn "unit failed" alpha = a realization = r exception = e
        end
    end

    counts = isfile(counts_path) ? CSV.read(counts_path, DataFrame) : DataFrame()
    transitions = isempty(counts) ? DataFrame() : build_transitions(counts, cfg)
    summary = isempty(counts) ? DataFrame() : build_summary(counts)
    isempty(transitions) || CSV.write(joinpath(outdir, "transitions.csv"), transitions)
    isempty(summary)     || CSV.write(joinpath(outdir, "summary.csv"), summary)

    return (; outdir, counts, transitions, summary, config = cfg)
end

"""
    build_transitions(counts, cfg) -> DataFrame

One row per (alpha, realization), keeping BOTH transition gains as a matched pair (never only
their difference) so pairwise plots remain possible later.
"""
function build_transitions(counts::DataFrame, cfg::Q2Config)
    rows = NamedTuple[]
    theory = Dict{Float64,Float64}()   # cache: predict_critical_gain depends only on (N, alpha)
    for grp in groupby(counts, [:alpha, :realization])
        s = sort(grp, :g)
        a = first(s.alpha)
        g_eig = first(s.g_star_eig)
        g_mle = interp_zero_crossing(s.g, s.mle)
        g_th  = get!(theory, a) do
            try predict_critical_gain(cfg.N, a; n_samples = 2000) catch; NaN end
        end
        push!(rows, (; alpha = a, realization = first(s.realization),
                     seed = first(s.seed), rho_W0 = first(s.rho_W0),
                     g_star_eig = g_eig, g_star_mle = g_mle, g_star_theory = g_th,
                     delta = g_mle - g_eig, ratio = g_mle / g_eig))
    end
    return DataFrame(rows)
end

_sem(v) = (f = [x for x in v if x isa Real && isfinite(x)];
           length(f) < 2 ? NaN : std(f) / sqrt(length(f)))
_mn(v)  = (f = [x for x in v if x isa Real && isfinite(x)]; isempty(f) ? NaN : mean(f))

"""
    build_summary(counts) -> DataFrame

Per (alpha, g): mean and standard error across realizations for both counts.
"""
function build_summary(counts::DataFrame)
    rows = NamedTuple[]
    for grp in groupby(counts, [:alpha, :g])
        push!(rows, (; alpha = first(grp.alpha), g = first(grp.g),
                     n_realizations = nrow(grp),
                     n_lyap_positive_mean = _mn(grp.n_lyap_positive),
                     n_lyap_positive_sem  = _sem(grp.n_lyap_positive),
                     n_eig_outside_mean   = _mn(grp.n_eig_outside),
                     n_eig_outside_sem    = _sem(grp.n_eig_outside),
                     mle_mean = _mn(grp.mle), mle_sem = _sem(grp.mle)))
    end
    return sort(DataFrame(rows), [:alpha, :g])
end

"""
    build_delta(transitions) -> DataFrame

delta(alpha): mean +/- SEM over REALIZATION-LEVEL deltas (computed per realization first).
"""
function build_delta(transitions::DataFrame)
    rows = NamedTuple[]
    for grp in groupby(transitions, :alpha)
        push!(rows, (; alpha = first(grp.alpha), n_realizations = nrow(grp),
                     delta_mean = _mn(grp.delta), delta_sem = _sem(grp.delta),
                     ratio_mean = _mn(grp.ratio), ratio_sem = _sem(grp.ratio),
                     g_star_eig_mean = _mn(grp.g_star_eig), g_star_eig_sem = _sem(grp.g_star_eig),
                     g_star_mle_mean = _mn(grp.g_star_mle), g_star_mle_sem = _sem(grp.g_star_mle)))
    end
    return sort(DataFrame(rows), :alpha)
end

# =====================================================================================
# Calibration — measure before committing to a multi-day run
# =====================================================================================

"""
    calibrate(cfg; alpha=last(cfg.alphas)) -> NamedTuple

Time ONE (alpha, realization, gain) cell at the real N and project the full sweep's wall time.
"""
function calibrate(cfg::Q2Config; alpha::Float64 = last(cfg.alphas))
    validate(cfg)
    println("Calibrating at N=$(cfg.N), k=$(lyap_k(cfg)), acc_T=$(cfg.acc_T), alpha=$alpha ...")
    t_eig = @elapsed rnn = draw_W0(cfg, alpha, cfg.master_seed)
    t_ev  = @elapsed rho = spectral_radius(rnn.W)
    t_ly  = @elapsed spec = lyap_at_gain!(cfg, rnn, 1 / rho)

    cells = length(cfg.alphas) * cfg.n_realizations * length(cfg.g_factors)
    core_s = cells * t_ly
    wall_h = core_s / max(Threads.nthreads(), 1) / 3600
    println("  draw W0        : $(round(t_eig; digits=2)) s")
    println("  eigvals(W0)    : $(round(t_ev; digits=2)) s  (once per realization; whole gain sweep is free)")
    println("  one Lyap cell  : $(round(t_ly; digits=1)) s  ($(round(1000*t_ly/cfg.acc_T; digits=2)) ms/acc-step)")
    println("  rho(W0)=$(round(rho; digits=4))  g*_eig=$(round(1/rho; digits=4))  MLE=$(round(spec[1]; digits=4))  #pos=$(count(>(0), spec))")
    println("  cells          : $cells")
    println("  projected      : $(round(core_s/3600; digits=1)) core-hours -> $(round(wall_h; digits=1)) h wall on $(Threads.nthreads()) threads")
    return (; t_lyap = t_ly, cells, core_hours = core_s / 3600, wall_hours = wall_h, rho, mle = spec[1])
end
