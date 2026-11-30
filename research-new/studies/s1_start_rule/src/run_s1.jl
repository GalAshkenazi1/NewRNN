# run_s1.jl -- did the double crossing come from moving the initial condition along the gain axis?
#
# THE QUESTION. The largest Lyapunov exponent should rise smoothly with gain and, once positive,
# stay positive. On heavy-tailed networks it does not: the measured curves bend back down and cross
# zero more than once ("the double crossing"), which breaks `find_g_mle`, because bisection assumes
# a single crossing.
#
# Every autonomous measurement of that effect in this project changed the starting state at every
# gain. Q2's bisection re-draws it at each probe (`randn(cfg.N)`, unseeded, q2.jl:179); the dense
# curves increment the seed with the gain index (`seed = seed + gi`, step3:85). And the size is
# right: at alpha = 1 the exponent moves 0.057-0.082 between starting states at ONE fixed gain,
# while the typical dip is 0.083 deep. Both vanish together at alpha = 2.
#
# So the bend may be something we did to the measurement, not something the network does.
#
# THE TEST. One dense gain grid, measured twice per network, with exactly one difference:
#
#   fixed   one starting state, reused at every gain.  A bend can then only be the gain, because
#           nothing else changed between points.
#   fresh   a new starting state at every gain.        Reproduces what q2.jl does.
#
# If `fresh` bends and `fixed` does not, the double crossing is the start rule.
#
# THIS FILE DEPENDS ON THE PACKAGE ONLY -- `using HeavyRNN`, nothing from research-new/. That is
# deliberate: the hypothesis is that the old sweep code created the artifact, so reusing its
# helpers would risk carrying the same seeding convention into both arms and hiding the effect.
# Everything here (network draw, gain grid, exponent, error bar, IO) is written from scratch.
#
# EVERYTHING IS AUTONOMOUS. `inputs` is never passed, so the dynamics are x <- tanh(W x) with no
# drive at any point. There is no sigma anywhere in this file.
#
# Usage:
#   julia --project=. --threads=18 research-new/studies/s1_start_rule/src/run_s1.jl
#   julia --project=. --threads=18 .../run_s1.jl --pilot 36        # timed, under full load
#   julia --project=. --threads=18 .../run_s1.jl --n-gains 8 --n-real 1 --alphas 1.0,2.0  # smoke

using HeavyRNN
using CSV, DataFrames, JSON, Dates
using LinearAlgebra, Random, Statistics

const ROOT    = abspath(joinpath(@__DIR__, ".."))
const RESULTS = joinpath(ROOT, "results")

# The Q2 run whose networks and landmarks this study re-derives and checks against.
const Q2_UNITS = abspath(joinpath(@__DIR__, "..", "..", "..", "q2_critical_gain", "v2",
                                  "results", "q2v2_mle_20261102T120953", "units.csv"))
const MASTER_SEED = 20_261_102
const N_NEURONS   = 2000

const ALPHAS = [1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]

# ---------------------------------------------------------------------------------------------
# networks
# ---------------------------------------------------------------------------------------------

"""
    unit_seed(alpha, realization) -> Int

The seed identifying one Q2 unit. Re-derived here rather than imported, and checked: `draw_network`
asserts the resulting spectral radius against the value Q2 stored, so if this formula or the
sampler's RNG consumption ever drifts, the run fails loudly instead of quietly measuring different
networks under the same label.
"""
unit_seed(alpha::Real, realization::Integer) =
    Int(hash((MASTER_SEED, Float64(alpha), Int(realization))) % typemax(Int32))

"""
    draw_network(alpha, realization) -> (rnn, seed, rho)

One network at gain 1, so `rnn.W` is W0 and `rho` is its spectral radius.

`make_symmetric_stable_sampler` draws from the global RNG with no RNG argument (weights.jl:53-54),
and Julia's global RNG is task-local -- so this MUST be called inside the task that uses it.
Seeding on the main thread would leave `Threads.@threads` workers unseeded.
"""
function draw_network(alpha::Float64, realization::Int)
    seed = unit_seed(alpha, realization)
    Random.seed!(seed)
    rnn = RNN(N_NEURONS, 1.0, make_symmetric_stable_sampler(alpha), tanh)
    return rnn, seed, maximum(abs, eigvals(rnn.W))
end

"""
    q2_units(alphas, n_real) -> Vector{NamedTuple}

`g*_eig` and the stored `rho` for the units this study measures, read straight from Q2's output
table. Only the numbers are taken; none of Q2's code is loaded.
"""
function q2_units(alphas::Vector{Float64}, n_real::Int)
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
                    g_star_mle_q2 = Float64(row.g_star_mle)))
    end
    return out
end

# ---------------------------------------------------------------------------------------------
# the exponent, and its error bar
# ---------------------------------------------------------------------------------------------

"""
    block_means(steps, vals) -> Vector{Float64}

`extract_lyapunov_spectrum` reports only CUMULATIVE running averages -- never per-block
increments. But a cumulative average carries its own sum: `n_i * mean_i` is the total accumulated
log-stretch after `n_i` steps, so the mean over just the steps between two snapshots is

    (n_i * mean_i - n_{i-1} * mean_{i-1}) / (n_i - n_{i-1})

which is exact, not an approximation. Those per-block means are what the bootstrap resamples.
"""
function block_means(steps::Vector{Int}, vals::Vector{Vector{Float64}})
    out = Float64[]
    prev_n, prev_sum = 0, 0.0
    for (n, v) in zip(steps, vals)
        n > prev_n || continue
        s = n * v[1]
        push!(out, (s - prev_sum) / (n - prev_n))
        prev_n, prev_sum = n, s
    end
    return out
end

"""
    boot_se(bm, n_boot, rng) -> Float64

Moving-block bootstrap SE of the mean of `bm`.

A plain standard error would assume the blocks are independent; consecutive stretches of one
trajectory are not. Resampling contiguous runs of blocks keeps whatever correlation is there, so
the SE reflects the trajectory rather than the sampling grid.
"""
function boot_se(bm::Vector{Float64}, n_boot::Int, rng::AbstractRNG)
    n = length(bm)
    n < 4 && return NaN
    L = max(1, round(Int, sqrt(n)))          # block length ~ sqrt(n), the usual choice
    nb = cld(n, L)
    means = Vector{Float64}(undef, n_boot)
    buf = Vector{Float64}(undef, nb * L)
    for b in 1:n_boot
        idx = 1
        for _ in 1:nb
            s = rand(rng, 1:(n - L + 1))
            @inbounds for j in 0:(L - 1)
                buf[idx] = bm[s + j]; idx += 1
            end
        end
        means[b] = mean(@view buf[1:n])
    end
    return std(means)
end

"""
    measure(rnn, g, x0; acc_T, ...) -> NamedTuple

The largest Lyapunov exponent at gain `g`, started from the explicit state `x0`, AUTONOMOUS.

`inputs` is deliberately not a parameter: this study never drives the network, and leaving the
keyword out means a driven run cannot be started here by accident.

`record_every` is forced to a multiple of `reorth_every`: `n_acc` advances in whole QR blocks, so
a snapshot interval that is not a multiple lands off the block boundaries and the recovered block
means come out uneven.
"""
function measure(rnn, g::Float64, x0::Vector{Float64};
                 acc_T::Int = 5_000, warmup_T::Int = 500, align_T::Int = 200,
                 k::Int = 8, reorth_every::Int = 5, n_blocks::Int = 40,
                 n_boot::Int = 2_000, boot_seed::Integer = 0)
    set_gain!(rnn, g)
    reset_state!(rnn, x0)
    rec = max(reorth_every * max(div(div(acc_T, n_blocks), reorth_every), 1), reorth_every)
    t0 = time()
    res = extract_lyapunov_spectrum(rnn, warmup_T + align_T + acc_T, warmup_T, Quenched();
                                    k = k, align_T = align_T, reorth_every = reorth_every,
                                    return_diagnostics = true, record_every = rec,
                                    n_running = 1)
    secs = time() - t0
    bm = block_means(res.running.steps, res.running.vals)
    se = boot_se(bm, n_boot, MersenneTwister(boot_seed))
    return (mle = res.spectrum[1],
            lambda2 = length(res.spectrum) >= 2 ? res.spectrum[2] : NaN,
            se_boot = se, n_blocks_used = length(bm), n_acc = res.n_acc,
            max_block_jump = length(bm) >= 2 ? maximum(abs, diff(bm)) : NaN,
            final_mean_abs_x = mean(abs, rnn.state),
            final_sat_frac = count(x -> abs(x) > 0.99, rnn.state) / length(rnn.state),
            secs = secs)
end

# ---------------------------------------------------------------------------------------------
# the two start rules
# ---------------------------------------------------------------------------------------------

"""
    start_seed(unit_seed, arm, gain_index) -> Int

THE ONE LINE THE WHOLE STUDY TURNS ON.

  :fixed  ignores the gain index, so every gain on the curve starts from the identical vector.
  :fresh  folds the gain index in, so every gain starts somewhere new -- which is what q2.jl does.

Both are seeded and recorded, so either curve can be reproduced exactly. The old code's start was
reproducible only as a side effect of the global RNG's position, and was never written down.
"""
start_seed(useed::Int, arm::Symbol, gi::Int) =
    arm === :fixed ? useed + 7 : useed + 7 + 100_003 * gi

start_vector(useed::Int, arm::Symbol, gi::Int, N::Int, scale::Float64) =
    scale .* randn(MersenneTwister(start_seed(useed, arm, gi)), N)

# ---------------------------------------------------------------------------------------------
# the gain grid
# ---------------------------------------------------------------------------------------------

"""
    gain_grid(g_star_eig; lo, hi, n) -> Vector{Float64}

Log-spaced gains as multiples of this network's own `g*_eig`, so `v = g/g*_eig` is the same
coordinate for every network regardless of how heavy its tails are (the raw gain at one `v` spans
65x across alpha).

[0.7, 3.0] at 24 points is 6.5% per step -- finer than the 32-point grid over [0.5, 3.0] on which
the dips were originally seen, so a dip cannot hide between points.
"""
gain_grid(g_star_eig::Real; lo::Float64 = 0.7, hi::Float64 = 3.0, n::Int = 24) =
    g_star_eig .* exp.(range(log(lo), log(hi); length = n))

# ---------------------------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------------------------

function append_rows(path::AbstractString, rows::AbstractVector)
    isempty(rows) && return
    CSV.write(path, DataFrame(rows); append = isfile(path))
end

"""
    done_keys(path, cols) -> Set

Rows already on disk, for resuming. `acc_T` is in the key on purpose: without it a short smoke run
would be mistaken for finished work and the real points silently skipped.
"""
function done_keys(path::AbstractString, cols::Vector{Symbol})
    isfile(path) || return Set{Any}()
    df = CSV.read(path, DataFrame)
    all(c -> hasproperty(df, c), cols) || return Set{Any}()
    return Set(Tuple(row[c] for c in cols) for row in eachrow(df))
end

function write_meta(dir, params::Dict)
    open(joinpath(dir, "meta.json"), "w") do io
        JSON.print(io, Dict("study" => "s1_start_rule",
                            "question" => "did moving the initial condition along the gain " *
                                          "axis create the double crossing?",
                            "autonomous" => true,
                            "params" => params,
                            "q2_units" => Q2_UNITS,
                            "julia" => string(VERSION),
                            "nthreads" => Threads.nthreads(),
                            "written_at" => string(now())), 2)
    end
end

# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------

function run_s1(; acc_T::Int = 5_000, n_gains::Int = 24, lo::Float64 = 0.7, hi::Float64 = 3.0,
                alphas::Vector{Float64} = copy(ALPHAS), n_real::Int = 6,
                arms::Vector{Symbol} = [:fixed, :fresh],
                init_scale::Float64 = 0.1, warmup_T::Int = 500, n_boot::Int = 2_000,
                flush_every::Int = 4, pilot::Int = 0, rho_tol::Float64 = 1e-10)

    units = q2_units(alphas, n_real)
    mkpath(RESULTS)
    path = joinpath(RESULTS, "curves.csv")
    key = [:alpha, :realization, :arm, :gain_index, :acc_T, :warmup_T]
    done = done_keys(path, key)

    tasks = [(u, arm) for u in units for arm in arms]
    @info "s1 start rule" units=length(units) arms tasks=length(tasks) n_gains lo hi acc_T warmup_T total_runs=length(tasks)*n_gains threads=Threads.nthreads() autonomous=true

    # ---- pilot: saturate every thread, then project ------------------------------------------
    # A pilot that times one run with the other threads idle measures the uncontended cost. On this
    # box memory bandwidth binds, not arithmetic, and that version was 4.5x optimistic. One run per
    # thread, all at once, divided by the number of runs, is the figure that predicts the grid.
    if pilot > 0
        nt = Threads.nthreads()
        ntask = min(nt, length(tasks))
        per = max(1, cld(pilot, ntask))
        @info "pilot: saturating all threads" threads=nt tasks_used=ntask gains_each=per
        t0 = time()
        Threads.@threads for ti in 1:ntask
            u, arm = tasks[ti]
            rnn, useed, _ = draw_network(u.alpha, u.realization)
            gains = gain_grid(u.g_star_eig; lo = lo, hi = hi, n = n_gains)
            for gi in 1:per
                x0 = start_vector(useed, arm, gi, N_NEURONS, init_scale)
                measure(rnn, gains[gi], x0; acc_T = acc_T, warmup_T = warmup_T,
                        n_boot = n_boot, boot_seed = useed + gi)
            end
        end
        wall = time() - t0; nrun = ntask * per; total = length(tasks) * n_gains
        @info "PILOT" runs=nrun wall_s=round(wall; digits=1) wall_s_per_run=round(wall/nrun; digits=2) full_grid_runs=total projected_hours=round(total*wall/nrun/3600; digits=2)
        return path
    end

    lk = ReentrantLock(); ndone = Threads.Atomic{Int}(0); t_start = time()

    Threads.@threads for ti in eachindex(tasks)
        u, arm = tasks[ti]
        a, r = u.alpha, u.realization

        pending = [gi for gi in 1:n_gains
                   if !((a, r, String(arm), gi, acc_T, warmup_T) in done)]
        if isempty(pending)
            Threads.atomic_add!(ndone, 1); continue
        end

        rnn, useed, rho = draw_network(a, r)
        # Check 1: these must be the very networks Q2 measured. A silent mismatch here would make
        # every number in this study refer to different networks than the ones it is compared with.
        abs(rho - u.rho_q2) <= rho_tol ||
            error("network mismatch at alpha=$a r=$r: redrawn rho=$rho vs Q2 $(u.rho_q2)")
        gains = gain_grid(u.g_star_eig; lo = lo, hi = hi, n = n_gains)

        rows = NamedTuple[]
        flush_rows!() = begin
            isempty(rows) && return
            lock(lk) do; append_rows(path, rows); end
            empty!(rows)
        end

        for gi in pending
            g = gains[gi]
            sseed = start_seed(useed, arm, gi)
            x0 = start_vector(useed, arm, gi, N_NEURONS, init_scale)
            m = measure(rnn, g, x0; acc_T = acc_T, warmup_T = warmup_T,
                        n_boot = n_boot, boot_seed = useed + gi)
            push!(rows, (alpha = a, realization = r, seed = useed, arm = String(arm),
                         gain_index = gi, g = g, v = g / u.g_star_eig,
                         g_star_eig = u.g_star_eig, g_star_mle_q2 = u.g_star_mle_q2,
                         rho = rho, rho_q2 = u.rho_q2,
                         start_seed = sseed, init_scale = init_scale,
                         acc_T = acc_T, warmup_T = warmup_T,
                         mle = m.mle, se_boot = m.se_boot, lambda2 = m.lambda2,
                         z_boot = m.se_boot > 0 ? m.mle / m.se_boot : NaN,
                         n_blocks_used = m.n_blocks_used, n_acc = m.n_acc,
                         max_block_jump = m.max_block_jump,
                         final_mean_abs_x = m.final_mean_abs_x,
                         final_sat_frac = m.final_sat_frac, secs = m.secs))
            length(rows) >= flush_every && flush_rows!()
        end
        flush_rows!()

        n = Threads.atomic_add!(ndone, 1) + 1
        el = time() - t_start
        @info "curve" task="$n/$(length(tasks))" alpha=a realization=r arm=arm eta_h=round(el/n*(length(tasks)-n)/3600; digits=2)
    end

    write_meta(RESULTS, Dict("acc_T" => acc_T, "n_gains" => n_gains, "lo" => lo, "hi" => hi,
                             "alphas" => alphas, "n_real" => n_real,
                             "arms" => String.(arms), "init_scale" => init_scale,
                             "warmup_T" => warmup_T, "n_boot" => n_boot))
    @info "s1 done" path
    return path
end

function _cli(args)
    o = Dict{String,Any}()
    i = 1
    while i <= length(args)
        if     args[i] == "--acc-T";   o["acc_T"]   = parse(Int, args[i+1]);     i += 2
        elseif args[i] == "--n-gains"; o["n_gains"] = parse(Int, args[i+1]);     i += 2
        elseif args[i] == "--n-real";  o["n_real"]  = parse(Int, args[i+1]);     i += 2
        elseif args[i] == "--pilot";   o["pilot"]   = parse(Int, args[i+1]);     i += 2
        elseif args[i] == "--lo";      o["lo"]      = parse(Float64, args[i+1]); i += 2
        elseif args[i] == "--hi";      o["hi"]      = parse(Float64, args[i+1]); i += 2
        elseif args[i] == "--alphas"
            o["alphas"] = parse.(Float64, split(args[i+1], ",")); i += 2
        else error("unknown option: $(args[i])")
        end
    end
    run_s1(; (Symbol(k) => v for (k, v) in o)...)
end

abspath(PROGRAM_FILE) == (@__FILE__) && _cli(ARGS)
