# run_s2.jl -- how does alpha affect the spread of the MLE across initial conditions?
#
# THE QUESTION. If we keep `g*_MLE` as the upper anchor of the gain ladder, we have to say how
# reliable it is, and the suspicion is that it is much less reliable at low alpha. `g*_MLE` is the
# gain where the largest Lyapunov exponent crosses zero, found by bisection -- and a bisection is
# only meaningful if the exponent at a given gain is a property of the NETWORK. If instead it
# depends on where the trajectory started, then there is no single number to find, and how badly
# that is true should depend on alpha.
#
# So: at a handful of gains, measure the exponent from many different starting states, and report
# the spread as a function of alpha.
#
# WHAT MAKES THE ANSWER BELIEVABLE. The gain v = 0.90 is a control. Below criticality every
# trajectory decays to the same place, so every starting state MUST give the same exponent. If the
# spread is not ~0 there, the spread everywhere else is the measurement and not the networks, and
# nothing else in the output means anything.
#
# WHY AMPLITUDE IS ON THE AXIS. Starts vary in direction AND in size. If a second attractor is a
# saturated state, its basin may only be reachable from a large start, and varying direction alone
# at a fixed small amplitude would never find it. 3 directions x 3 amplitudes {0.01, 0.1, 1.0}.
#
# THIS FILE DEPENDS ON THE PACKAGE ONLY -- `using HeavyRNN`, nothing from research-new/, and
# nothing from study 1 either. The two studies are deliberately separate programs: the thing under
# investigation is whether our own measurement code manufactured an effect, and a shared helper is
# exactly how such a thing propagates unnoticed.
#
# EVERYTHING IS AUTONOMOUS. `inputs` is never passed: x <- tanh(W x), no drive, no sigma.
#
# Usage:
#   julia --project=. --threads=18 research-new/studies/s2_start_spread/src/run_s2.jl
#   julia --project=. --threads=18 .../run_s2.jl --pilot 36
#   julia --project=. --threads=18 .../run_s2.jl --n-real 1 --alphas 1.0,2.0   # smoke

using HeavyRNN
using CSV, DataFrames, JSON, Dates
using LinearAlgebra, Random, Statistics

const ROOT    = abspath(joinpath(@__DIR__, ".."))
const RESULTS = joinpath(ROOT, "results")

const Q2_UNITS = abspath(joinpath(@__DIR__, "..", "..", "..", "q2_critical_gain", "v2",
                                  "results", "q2v2_mle_20261102T120953", "units.csv"))
const MASTER_SEED = 20_261_102
const N_NEURONS   = 2000

const ALPHAS = [1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]

# The gains, as multiples of each network's own g*_eig.
#   0.90  the control: below criticality, every start must agree
#   1.05  just above -- where Q2's bisection most often landed (median 1.12-1.49 by alpha)
#   1.30, 1.70, 2.20  spanning the rest of the region where g*_MLE is reported
const VS = [0.90, 1.05, 1.30, 1.70, 2.20]

# ---------------------------------------------------------------------------------------------
# networks
# ---------------------------------------------------------------------------------------------

network_seed(alpha::Real, realization::Integer) =
    Int(hash((MASTER_SEED, Float64(alpha), Int(realization))) % typemax(Int32))

"""
    build_network(alpha, realization) -> (rnn, seed, rho)

The network at gain 1. `make_symmetric_stable_sampler` uses the global RNG and takes no RNG
argument, and Julia's global RNG is task-local -- so this must be called inside the worker task,
not seeded once on the main thread.
"""
function build_network(alpha::Float64, realization::Int)
    s = network_seed(alpha, realization)
    Random.seed!(s)
    rnn = RNN(N_NEURONS, 1.0, make_symmetric_stable_sampler(alpha), tanh)
    return rnn, s, maximum(abs, eigvals(rnn.W))
end

function load_units(alphas::Vector{Float64}, n_real::Int)
    isfile(Q2_UNITS) || error("Q2 units table not found: $Q2_UNITS")
    df = CSV.read(Q2_UNITS, DataFrame)
    out = NamedTuple[]
    for a in alphas, r in 1:n_real
        i = findfirst(row -> isapprox(row.alpha, a; atol = 1e-12) && row.realization == r,
                      eachrow(df))
        i === nothing && error("no Q2 unit for alpha=$a realization=$r")
        row = df[i, :]
        push!(out, (alpha = Float64(a), realization = Int(r),
                    g_star_eig = Float64(row.g_star_eig),
                    rho_q2 = Float64(row.rho_W0),
                    g_star_mle_q2 = Float64(row.g_star_mle),
                    v_mle_q2 = Float64(row.g_star_mle) / Float64(row.g_star_eig)))
    end
    return out
end

# ---------------------------------------------------------------------------------------------
# the exponent and its error bar
# ---------------------------------------------------------------------------------------------

"""
    per_block(steps, cum) -> Vector{Float64}

The package reports cumulative running averages only. A cumulative average carries its own total
(`n_i * mean_i` is the accumulated log-stretch), so the mean over the steps between two snapshots
is `(n_i*mean_i - n_{i-1}*mean_{i-1}) / (n_i - n_{i-1})` -- exact, not an approximation.
"""
function per_block(steps::Vector{Int}, cum::Vector{Vector{Float64}})
    out = Float64[]
    pn, ps = 0, 0.0
    for (n, c) in zip(steps, cum)
        n > pn || continue
        s = n * c[1]
        push!(out, (s - ps) / (n - pn))
        pn, ps = n, s
    end
    return out
end

"""
    block_bootstrap_se(x, n_boot, rng) -> Float64

Moving-block bootstrap. Consecutive blocks of one trajectory are correlated, so resampling
individual blocks independently would understate the error; resampling contiguous runs preserves
whatever correlation is present.
"""
function block_bootstrap_se(x::Vector{Float64}, n_boot::Int, rng::AbstractRNG)
    n = length(x)
    n < 4 && return NaN
    L = max(1, round(Int, sqrt(n)))
    nb = cld(n, L)
    buf = Vector{Float64}(undef, nb * L)
    ms = Vector{Float64}(undef, n_boot)
    for b in 1:n_boot
        i = 1
        for _ in 1:nb
            s = rand(rng, 1:(n - L + 1))
            @inbounds for j in 0:(L-1); buf[i] = x[s+j]; i += 1; end
        end
        ms[b] = mean(@view buf[1:n])
    end
    return std(ms)
end

"""
    exponent_from(rnn, g, x0; ...) -> NamedTuple

Largest Lyapunov exponent at gain `g` from the explicit starting state `x0`, AUTONOMOUS.
No `inputs` keyword exists on this function, so no drive can be introduced here by accident.

`record_every` is snapped to a multiple of `reorth_every`: accumulation advances in whole QR
blocks, so an interval that is not a multiple produces uneven blocks.
"""
function exponent_from(rnn, g::Float64, x0::Vector{Float64};
                       acc_T::Int = 5_000, warmup_T::Int = 500, align_T::Int = 200,
                       k::Int = 8, reorth_every::Int = 5, want_blocks::Int = 40,
                       n_boot::Int = 2_000, boot_seed::Integer = 0)
    set_gain!(rnn, g)
    reset_state!(rnn, x0)
    rec = max(reorth_every * max(div(div(acc_T, want_blocks), reorth_every), 1), reorth_every)
    t0 = time()
    r = extract_lyapunov_spectrum(rnn, warmup_T + align_T + acc_T, warmup_T, Quenched();
                                  k = k, align_T = align_T, reorth_every = reorth_every,
                                  return_diagnostics = true, record_every = rec, n_running = 1)
    secs = time() - t0
    bl = per_block(r.running.steps, r.running.vals)
    return (mle = r.spectrum[1],
            lambda2 = length(r.spectrum) >= 2 ? r.spectrum[2] : NaN,
            se_boot = block_bootstrap_se(bl, n_boot, MersenneTwister(boot_seed)),
            n_blocks = length(bl), n_acc = r.n_acc,
            max_block_jump = length(bl) >= 2 ? maximum(abs, diff(bl)) : NaN,
            mean_abs_x = mean(abs, rnn.state),
            max_abs_x = maximum(abs, rnn.state),
            sat_frac = count(x -> abs(x) > 0.99, rnn.state) / length(rnn.state),
            secs = secs)
end

# ---------------------------------------------------------------------------------------------
# the starting states -- the axis this study is about
# ---------------------------------------------------------------------------------------------

"""
    start_state(seed, dir, scale, N) -> Vector{Float64}

Start number `dir` at amplitude `scale`. The direction seed depends only on `dir`, so the same
direction is reused across amplitudes and across gains: that makes "direction" and "amplitude"
separable in the analysis instead of confounded.

Every start is seeded and written to the output table. The old code's starts came from wherever
the global RNG happened to be and were never recorded, which is why none of its spreads could be
attributed to anything.
"""
function start_state(seed::Int, dir::Int, scale::Float64, N::Int)
    v = randn(MersenneTwister(seed + 31 * dir), N)
    return scale .* v
end

# ---------------------------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------------------------

function append_rows(path::AbstractString, rows::AbstractVector)
    isempty(rows) && return
    CSV.write(path, DataFrame(rows); append = isfile(path))
end

function existing_keys(path::AbstractString, cols::Vector{Symbol})
    isfile(path) || return Set{Any}()
    df = CSV.read(path, DataFrame)
    all(c -> hasproperty(df, c), cols) || return Set{Any}()
    return Set(Tuple(row[c] for c in cols) for row in eachrow(df))
end

function save_meta(dir, params::Dict)
    open(joinpath(dir, "meta.json"), "w") do io
        JSON.print(io, Dict("study" => "s2_start_spread",
                            "question" => "how does alpha affect the spread of the MLE across " *
                                          "initial conditions?",
                            "autonomous" => true,
                            "params" => params, "q2_units" => Q2_UNITS,
                            "julia" => string(VERSION), "nthreads" => Threads.nthreads(),
                            "written_at" => string(now())), 2)
    end
end

# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------

function run_s2(; acc_T::Int = 5_000,
                alphas::Vector{Float64} = copy(ALPHAS), n_real::Int = 8,
                vs::Vector{Float64} = copy(VS),
                n_dirs::Int = 3, scales::Vector{Float64} = [0.01, 0.1, 1.0],
                warmup_T::Int = 500, n_boot::Int = 2_000,
                flush_every::Int = 6, pilot::Int = 0, rho_tol::Float64 = 1e-10)

    units = load_units(alphas, n_real)
    mkpath(RESULTS)
    path = joinpath(RESULTS, "runs.csv")
    key = [:alpha, :realization, :v_index, :dir, :scale, :acc_T, :warmup_T]
    done = existing_keys(path, key)

    starts = [(d, s) for d in 1:n_dirs for s in scales]
    @info "s2 start spread" units=length(units) vs n_starts=length(starts) total_runs=length(units)*length(vs)*length(starts) acc_T warmup_T threads=Threads.nthreads() autonomous=true

    # ---- pilot under full load ---------------------------------------------------------------
    # One run at a time with the other threads idle measures the uncontended cost; on this box
    # memory bandwidth binds and that figure was 4.5x optimistic. Saturate, then divide.
    if pilot > 0
        nt = Threads.nthreads(); ntask = min(nt, length(units))
        per = max(1, cld(pilot, ntask))
        @info "pilot: saturating all threads" threads=nt units_used=ntask runs_each=per
        t0 = time()
        Threads.@threads for ti in 1:ntask
            u = units[ti]
            rnn, s, _ = build_network(u.alpha, u.realization)
            for j in 1:per
                d, sc = starts[mod1(j, length(starts))]
                exponent_from(rnn, vs[1] * u.g_star_eig, start_state(s, d, sc, N_NEURONS);
                              acc_T = acc_T, warmup_T = warmup_T, n_boot = n_boot, boot_seed = j)
            end
        end
        wall = time() - t0; nrun = ntask * per
        total = length(units) * length(vs) * length(starts)
        @info "PILOT" runs=nrun wall_s=round(wall; digits=1) wall_s_per_run=round(wall/nrun; digits=2) full_grid_runs=total projected_hours=round(total*wall/nrun/3600; digits=2)
        return path
    end

    lk = ReentrantLock(); ndone = Threads.Atomic{Int}(0); t0 = time()

    # One task per network: the weight draw and the eigensolve are shared by all of its gains and
    # starts, which is the only expensive thing that can be shared.
    Threads.@threads for ui in eachindex(units)
        u = units[ui]
        a, r = u.alpha, u.realization

        pending = [(vi, d, sc) for vi in eachindex(vs) for (d, sc) in starts
                   if !((a, r, vi, d, sc, acc_T, warmup_T) in done)]
        if isempty(pending)
            Threads.atomic_add!(ndone, 1); continue
        end

        rnn, nseed, rho = build_network(a, r)
        # These must be the same networks whose g*_MLE is being judged. A silent mismatch would
        # make the reliability numbers refer to different networks than the ones reported.
        abs(rho - u.rho_q2) <= rho_tol ||
            error("network mismatch at alpha=$a r=$r: rho=$rho vs Q2 $(u.rho_q2)")

        rows = NamedTuple[]
        flush!() = begin
            isempty(rows) && return
            lock(lk) do; append_rows(path, rows); end
            empty!(rows)
        end

        for (vi, d, sc) in pending
            v = vs[vi]
            g = v * u.g_star_eig
            x0 = start_state(nseed, d, sc, N_NEURONS)
            e = exponent_from(rnn, g, x0; acc_T = acc_T, warmup_T = warmup_T,
                              n_boot = n_boot, boot_seed = nseed + 17 * vi + d)
            push!(rows, (alpha = a, realization = r, seed = nseed,
                         v_index = vi, v = v, g = g, g_star_eig = u.g_star_eig,
                         g_star_mle_q2 = u.g_star_mle_q2, v_mle_q2 = u.v_mle_q2,
                         rho = rho, rho_q2 = u.rho_q2,
                         dir = d, scale = sc, start_seed = nseed + 31 * d,
                         acc_T = acc_T, warmup_T = warmup_T,
                         mle = e.mle, se_boot = e.se_boot, lambda2 = e.lambda2,
                         z_boot = e.se_boot > 0 ? e.mle / e.se_boot : NaN,
                         n_blocks = e.n_blocks, n_acc = e.n_acc,
                         max_block_jump = e.max_block_jump,
                         mean_abs_x = e.mean_abs_x, max_abs_x = e.max_abs_x,
                         sat_frac = e.sat_frac, secs = e.secs))
            length(rows) >= flush_every && flush!()
        end
        flush!()

        n = Threads.atomic_add!(ndone, 1) + 1
        el = time() - t0
        @info "unit" task="$n/$(length(units))" alpha=a realization=r eta_h=round(el/n*(length(units)-n)/3600; digits=2)
    end

    save_meta(RESULTS, Dict("acc_T" => acc_T, "alphas" => alphas, "n_real" => n_real,
                            "vs" => vs, "n_dirs" => n_dirs, "scales" => scales,
                            "warmup_T" => warmup_T, "n_boot" => n_boot))
    @info "s2 done" path
    return path
end

function _cli(args)
    o = Dict{String,Any}()
    i = 1
    while i <= length(args)
        if     args[i] == "--acc-T";  o["acc_T"]  = parse(Int, args[i+1]); i += 2
        elseif args[i] == "--n-real"; o["n_real"] = parse(Int, args[i+1]); i += 2
        elseif args[i] == "--dirs";   o["n_dirs"] = parse(Int, args[i+1]); i += 2
        elseif args[i] == "--pilot";  o["pilot"]  = parse(Int, args[i+1]); i += 2
        elseif args[i] == "--alphas"
            o["alphas"] = parse.(Float64, split(args[i+1], ",")); i += 2
        elseif args[i] == "--vs"
            o["vs"] = parse.(Float64, split(args[i+1], ",")); i += 2
        else error("unknown option: $(args[i])")
        end
    end
    run_s2(; (Symbol(k) => v for (k, v) in o)...)
end

abspath(PROGRAM_FILE) == (@__FILE__) && _cli(ARGS)
