# q2.jl — Q2 v3: chaos onset under a RESOLVED-SIGN rule.
#
# v2 located chaos onset with `find_g_mle`: walk an 8-point probe ladder, take the FIRST adjacent
# pair whose exponents go from <=0 to >0, on the raw sign and nothing else. Near g*_eig the true
# exponent is ~0, so its MEASURED sign is set by convergence noise, and one spurious flip there is
# recorded as onset even when the exponent is decisively negative at much larger gains. Study 3
# measured the damage on v2's own saved probes: 78% of 1350 units move once a probe must clear a
# threshold, and the non-monotone count collapses 230/1350 -> 7/1350.
#
# v3 changes three things and nothing else:
#
#   1. THREE-WAY SIGNS. A probe is chaotic (mle > +thr), orderly (mle < -thr) or UNRESOLVED.
#      An unresolved probe ABSTAINS -- it is dropped from the sequence, so its resolved neighbours
#      become adjacent. It must never VETO a pair; v2's `analysis.jl::crossings(noise_tol)` makes
#      that mistake and keeps only 405 of 1350 units where abstention keeps 1338.
#
#   2. TWO-SIDED BISECTION. Bisecting toward mle = 0 is impossible under a threshold -- every
#      midpoint near the crossing is unresolved. Instead bisect two separately-monotone predicates,
#      P-(g) = mle < -thr and P+(g) = mle > +thr, giving a BAND [g_minus, g_plus] whose geometric
#      midpoint is g*_MLE. An unresolved midpoint is informative for BOTH (it proves
#      g_minus < mid < g_plus), so the search never stalls.
#
#   3. EXCLUSION. A network whose onset is not defined -- still non-monotone, no resolved crossing,
#      or an inconsistent bisection -- is FLAGGED, kept in units.csv, and filtered at plot time.
#
# STANDALONE ON PURPOSE. This file depends on HeavyRNN only; nothing from v1 or v2 is included.
# The small helpers that are shared (unit_seed, draw_W0, n_eig_outside, ...) are copied rather than
# imported, which costs a few dozen lines and buys immunity to later edits in the frozen studies --
# and avoids the include-chain hazard (there are no include guards anywhere in this project).

using LinearAlgebra, Statistics, Random, Dates
using DataFrames, CSV, JSON, NPZ
using HeavyRNN

# =====================================================================================
# Constants
# =====================================================================================

const V3_OUTPUT_ROOT = abspath(joinpath(@__DIR__, "..", "results"))

const DEFAULT_ALPHAS = [1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]

# MUST be 20_261_102, NOT v1/v2's DEFAULT_MASTER_SEED (20_261_021). The published v2 run took this
# from the CLI (v2/launch_acct_refine.sh). `unit_seed` hashes (master_seed, alpha, realization), so
# the wrong value measures 1350 DIFFERENT networks and silently voids every comparison with
# v2/s1/s2/s3. `assert_matches_v2` below makes that trap unhittable.
const MASTER_SEED = 20_261_102

const STATE_INIT_SCALE = 0.1      # x = 0 is a tanh fixed point; the start must be perturbed off it

# Exclusion reasons, in priority order: a unit can satisfy several, and this order is what
# `exclusion_reason` reports so the figure's categories stay disjoint.
const EXCLUSION_PRIORITY = ["no_resolved_negative", "no_resolved_positive",
                            "start_multistable", "non_monotone", "bisect_inconsistent",
                            "hit_maxiter"]

# Phase codes for the per-unit npz. NPZ cannot hold Julia string arrays.
const PHASE_LADDER, PHASE_EXTENSION, PHASE_BISECT, PHASE_SEBOOT = Int8(1), Int8(2), Int8(3), Int8(4)
const PHASE_RETEST = Int8(5)   # start-split retest: the SAME gain from other starting states

"""
    Q2ConfigV3(; kwargs...)

One v3 sweep. Defaults reproduce the published v2 measurement conditions exactly (`N`, `alphas`,
`mle_acc_T`, `mle_k`, `reorth_every`, `warmup_T`, `align_T`, `bisect_probe_factors`, `master_seed`),
so v3 differs from v2 in the crossing RULE alone and any difference between the runs is attributable.
"""
Base.@kwdef struct Q2ConfigV3
    alphas::Vector{Float64}   = copy(DEFAULT_ALPHAS)
    N::Int                    = 2000
    n_realizations::Int       = 150
    n_pilot::Int              = 3

    # --- Lyapunov measurement (v2-identical) ---
    mle_k::Int                = 8
    reorth_every::Int         = 5
    warmup_T::Int             = 500
    align_T::Int              = 200
    mle_acc_T::Int            = 5_000     # the PUBLISHED v2 value; 20_000 was only a struct default

    # --- error bar (ported from study 1) ---
    n_blocks::Int             = 40        # target per-block means for the moving-block bootstrap
    boot_n::Int               = 2_000

    # --- the rule ---
    mle_threshold::Float64    = 1e-3      # ~3 sigma; study 3 showed the answer is flat 1e-4..1e-2
    se_floor::Float64         = 1e-4      # floor for the se_boot variant; a degenerate SE reaches 1e-13
    se_mult::Float64          = 3.0       # se_boot variant threshold = max(se_mult*se_boot, se_floor)
    dual_rule::Bool           = true      # also bisect the se_boot rule, so both are quotable

    # --- bracketing ---
    bisect_probe_factors::Vector{Float64} = [0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 2.6]
    bisect_max_extensions::Int = 5
    bisect_maxiter::Int       = 26        # 20 silently truncates wide-bracket outlier-rho units
    bisect_rel_tol::Float64   = 1e-3      # floor only
    # Each endpoint is located to band_frac of the band, so the band WIDTH carries roughly twice
    # that relative error. 0.25 would mean a band known only to ~50% -- too loose for a quantity
    # that is itself the reported uncertainty. 0.10 gives ~20%, against true bands of ~1-30%.
    band_frac::Float64        = 0.10

    # --- exclusion switches ---
    exclude_non_monotone::Bool  = true
    exclude_no_crossing::Bool   = true
    exclude_inconsistent::Bool  = true

    # --- start-split retest ---
    # A unit whose sign flips back can be two quite different things: a genuine window in gain, or
    # a MULTISTABLE network whose two neighbouring measurements happened to land in different
    # basins. With one start per unit the second cause is largely removed, but it is not removed
    # for free: a network with two attractors can still be driven from one to the other by the
    # change in gain itself. So where a flip-back survives, the two offending gains are re-measured
    # from `n_retest_starts` further starts. Disagreement among them is reported as its own
    # exclusion reason rather than being folded into `non_monotone`.
    retest_start_split::Bool    = true
    n_retest_starts::Int        = 3       # extra starts per offending gain (variant 0 is reused)

    # --- eigenvalue side ---
    eigenmass_p::Float64      = 0.01
    eigen_factor_lo::Float64  = 0.4
    eigen_factor_hi::Float64  = 3.0
    eigen_n_points::Int       = 400

    # --- bookkeeping ---
    master_seed::Int          = MASTER_SEED
    # Distinguishes weight families that share a shape-parameter VALUE. `alphas` carries
    # alpha for Levy but sigma or lambda for the families in src/weight_families.jl, so
    # lognormal sigma=1.0 and Levy alpha=1.0 would otherwise hash to the same unit seed and
    # draw off the same RNG stream. 0 leaves every Levy seed and fingerprint bit-identical.
    seed_salt::Int            = 0
    output_root::String       = V3_OUTPUT_ROOT
    save_probes::Bool         = true
    n_boot::Int               = 2_000
    verify_against_v2::Bool   = true
    v2_units_csv::String      = abspath(joinpath(@__DIR__, "..", "..", "v2", "results",
                                                 "q2v2_mle_20261102T120953", "units.csv"))
end

total_T(cfg::Q2ConfigV3) = cfg.warmup_T + cfg.align_T + cfg.mle_acc_T

"""
    record_every_for(cfg) -> Int

Snapshot interval for the running estimate, forced to a whole multiple of `reorth_every`.

`extract_lyapunov_spectrum` fires a snapshot on `n_acc % record_every < steps_since_qr`, and `n_acc`
advances in whole QR blocks. A `record_every` that is not a multiple therefore lands off the block
boundaries: at `reorth_every = 5`, `record_every = 128` gives spacings alternating 125/130 and only
39 snapshots, so the recovered block means come out uneven. Study 1's line, verbatim.
"""
record_every_for(cfg::Q2ConfigV3) =
    max(cfg.reorth_every * max(div(div(cfg.mle_acc_T, cfg.n_blocks), cfg.reorth_every), 1),
        cfg.reorth_every)

function validate(cfg::Q2ConfigV3)
    isempty(cfg.alphas) && throw(ArgumentError("alphas must not be empty"))
    cfg.N >= 2 || throw(ArgumentError("N must be >= 2"))
    cfg.mle_acc_T >= 100 || throw(ArgumentError("mle_acc_T must be >= 100"))
    # Otherwise the final QR at t == T fires with a short steps_since_qr and the last block is ragged.
    cfg.mle_acc_T % cfg.reorth_every == 0 ||
        throw(ArgumentError("mle_acc_T ($(cfg.mle_acc_T)) must be a multiple of reorth_every ($(cfg.reorth_every))"))
    record_every_for(cfg) % cfg.reorth_every == 0 ||
        throw(ArgumentError("record_every must be a multiple of reorth_every"))
    cfg.mle_threshold > 0 || throw(ArgumentError("mle_threshold must be > 0"))
    0 < cfg.band_frac < 1 || throw(ArgumentError("band_frac must be in (0,1)"))
    length(cfg.bisect_probe_factors) >= 2 || throw(ArgumentError("need >= 2 probe factors"))
    issorted(cfg.bisect_probe_factors) ||
        throw(ArgumentError("bisect_probe_factors must be sorted ascending"))
    return cfg
end

to_dict(cfg::Q2ConfigV3) = Dict{String,Any}(string(f) => getfield(cfg, f)
                                            for f in fieldnames(Q2ConfigV3))

"""
    config_fingerprint(cfg) -> String

Hash of every field that changes what is MEASURED. Stored in `state.json`; a resume into a
directory whose fingerprint differs is refused. v2 had no such guard, so a smoke run there could be
mistaken for finished work.
"""
function config_fingerprint(cfg::Q2ConfigV3)
    h = hash((
        cfg.N, cfg.alphas, cfg.mle_k, cfg.reorth_every, cfg.warmup_T, cfg.align_T, cfg.mle_acc_T,
        cfg.n_blocks, cfg.boot_n, cfg.mle_threshold, cfg.se_floor, cfg.se_mult, cfg.dual_rule,
        cfg.bisect_probe_factors, cfg.bisect_max_extensions, cfg.bisect_maxiter, cfg.bisect_rel_tol,
        cfg.band_frac, cfg.retest_start_split, cfg.n_retest_starts, cfg.master_seed))
    # Folded in only when set, so every fingerprint written before weight families existed --
    # and therefore every existing run's resumability -- is unchanged.
    cfg.seed_salt == 0 || (h = hash((h, cfg.seed_salt)))
    return string(h; base = 16)
end

# =====================================================================================
# Networks (copied from v1/v2 so v3 stands alone)
# =====================================================================================

unit_seed(cfg::Q2ConfigV3, alpha::Real, realization::Integer) =
    Int((hash((cfg.master_seed, Float64(alpha), Int(realization))) ⊻ UInt(cfg.seed_salt))
        % typemax(Int32))

spectral_radius(W::AbstractMatrix) = maximum(abs, eigvals(Matrix(W)))

"""
    draw_W0(cfg, alpha, seed) -> rnn

One realization's unit-scale W0 (gain 1), symmetric alpha-stable weights.

`Random.seed!` must stay INSIDE the consuming task: Julia's default RNG is a `TaskLocalRNG` (so
seeding is task-local and race-free under `@threads`), and `make_symmetric_stable_sampler` takes no
RNG argument. A `@threads` task may run several loop iterations, so this per-iteration re-seed is
load-bearing -- do not hoist it out of the loop body.
"""
function draw_W0(cfg::Q2ConfigV3, alpha::Float64, seed::Integer)
    Random.seed!(seed)
    return RNN(cfg.N, 1.0, make_symmetric_stable_sampler(alpha), tanh)
end

n_eig_outside(abs_evs::AbstractVector{<:Real}, g::Real) = count(>(1 / g), abs_evs)

"""
    g_star_eigenmass_of(abs_evs, p) -> Float64

The gain at which a fraction `p` of eigenvalues sit outside the unit circle. Since
`eigvals(g*W0) = g*eigvals(W0)`, that is `1/quantile(|lambda|, 1-p)`. `p -> 0` recovers `1/rho`.
Not plotted in v3, but free from the same eigendecomposition and kept as a column.
"""
g_star_eigenmass_of(abs_evs::AbstractVector{<:Real}, p::Real) = 1 / quantile(abs_evs, 1 - p)

function pilot_anchor(cfg::Q2ConfigV3, alpha::Float64)
    rhos = Float64[]
    for p in 1:cfg.n_pilot
        rnn = draw_W0(cfg, alpha, hash((cfg.master_seed, alpha, :pilot, p)) % typemax(Int32))
        push!(rhos, spectral_radius(rnn.W))
    end
    return 1 / mean(rhos), rhos
end

eigen_gain_grid(cfg::Q2ConfigV3, g_anchor::Real) =
    g_anchor .* exp.(range(log(cfg.eigen_factor_lo), log(cfg.eigen_factor_hi);
                           length = cfg.eigen_n_points))

_finite(v) = [x for x in v if x isa Real && isfinite(x)]
_med_or(v, default) = (f = _finite(v); isempty(f) ? default : median(f))
_mn(v)  = (f = _finite(v); isempty(f) ? NaN : mean(f))
_sem(v) = (f = _finite(v); length(f) < 2 ? NaN : std(f) / sqrt(length(f)))

# =====================================================================================
# The error bar (ported verbatim from studies/s1_start_rule/src/run_s1.jl)
# =====================================================================================

"""
    block_means(steps, vals) -> Vector{Float64}

`extract_lyapunov_spectrum` reports only CUMULATIVE running averages, never per-block increments.
But a cumulative average carries its own sum: `n_i * mean_i` is the total accumulated log-stretch
after `n_i` steps, so the mean over just the steps between two snapshots is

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
    L = max(1, round(Int, sqrt(n)))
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

# =====================================================================================
# One measurement
# =====================================================================================

"""
    start_seed_for(useed, variant = 0) -> UInt64

The start-state seed. Keyed on the NETWORK ONLY, so every gain in a unit is measured from the
SAME starting state.

This was not always so, and the reason it is worth a long comment. v2 drew a fresh random start at
every measurement, and v3 first reproduced that while making it reproducible, by hashing
`(unit_seed, gain)`. That is order-independent and idempotent -- which is what a path-dependent
bisection needs, and what lets `verify.jl` assert bit-exact reproducibility -- but hashing the unit
ALONE has both of those properties too. The gain bought nothing and cost a great deal:

  where a network has more than one attractor, neighbouring gains can land in different ones, and
  the measured lambda(g) curve develops a kink that has nothing to do with gain.

The pilot caught exactly that. At alpha=1.25, r=2, g/g_eig=1.2415, six starts gave signs
`+ - - - + -` with lambda spanning 2.5e-2 -- one network, one gain, both answers. v3 had read that
as a non-monotone curve and excluded the unit. Comparing points on a curve requires holding the
start fixed, so the start is now a property of the unit.

What this does NOT do is make multistability go away: a sufficiently large change in gain can
still carry the trajectory from one attractor to the other. It makes it DETECTABLE, because any
flip-back that survives a fixed start can now be retested against other starts (see
`start_split_retest`) and reported for what it is.

`variant` is that retest and nothing else. `variant = 0` is the canonical start used for every
measurement on the main path; `variant >= 1` are the extra starts, drawn only at gains already
found to flip.
"""
start_seed_for(useed::Integer, variant::Integer = 0) =
    variant == 0 ? hash((UInt64(useed), 0x73746172745f7630)) :
                   hash((UInt64(useed), 0x73746172745f7630, Int64(variant)))

"""
    measure_mle(cfg, rnn, W0, useed, g) -> NamedTuple

The largest Lyapunov exponent at gain `g`, with a real error bar. AUTONOMOUS: `inputs` is never
passed, so the dynamics are `x <- tanh(W x)` and no drive can be introduced here by accident.

`rnn.W .= g .* W0` rather than v2's `set_gain!` (which does `W .*= g_new/g_old`). In-place
rescaling makes the measurement PATH-DEPENDENT -- the floating-point result at a gain depends on
which gains were visited before it -- which destroys bit-exact reproducibility and with it the
strongest verification test available. The pristine copy costs ~10 ms against ~82 s per evaluation.
"""
function measure_mle(cfg::Q2ConfigV3, rnn, W0::AbstractMatrix, useed::Integer, g::Float64;
                     variant::Integer = 0)
    rnn.W .= g .* W0
    rnn.g = g
    sseed = start_seed_for(useed, variant)
    rng = MersenneTwister(sseed)
    # An explicit RNG, never Random.seed! + randn: the latter would also reset the task RNG
    # mid-unit, perturbing anything else drawn later in this task.
    x0 = STATE_INIT_SCALE .* randn(rng, cfg.N)
    reset_state!(rnn, x0)

    t0 = time()
    res = extract_lyapunov_spectrum(rnn, total_T(cfg), cfg.warmup_T, Quenched();
                                    k = cfg.mle_k, align_T = cfg.align_T,
                                    reorth_every = cfg.reorth_every,
                                    return_diagnostics = true,
                                    record_every = record_every_for(cfg),
                                    n_running = 1)
    secs = time() - t0

    bm = block_means(res.running.steps, res.running.vals)
    se_boot = boot_se(bm, cfg.boot_n, MersenneTwister(sseed ⊻ 0x9e3779b97f4a7c15))

    # v2's convergence proxy, kept for continuity with the published run and for study 3's readers.
    vals = [v[1] for v in res.running.vals]
    mle_se = if length(vals) >= 4
        tail = vals[max(1, div(length(vals), 2)):end]
        length(tail) >= 2 ? std(tail) : NaN
    else
        NaN
    end

    return (g = g,
            mle = res.spectrum[1],
            lambda2 = length(res.spectrum) >= 2 ? res.spectrum[2] : NaN,
            se_boot = se_boot,
            mle_se = mle_se,
            n_blocks_used = length(bm),
            n_acc = res.n_acc,
            # running.vals are RE-SORTED at every snapshot, so v[1] is the max over running
            # averages, not a fixed QR index. If lambda1 and lambda2 are near-degenerate their
            # identity can swap between snapshots and inject a spurious jump here. Flagged, not fixed.
            max_block_jump = length(bm) >= 2 ? maximum(abs, diff(bm)) : NaN,
            final_sat_frac = count(x -> abs(x) > 0.99, rnn.state) / length(rnn.state),
            start_seed = sseed, variant = Int(variant),
            secs = secs)
end

"""
    MeasureStore

Every measurement taken for one unit, keyed by rounded gain so the two rules share evaluations.
The se_boot pass therefore costs new simulation only where its band reaches beyond the band the
constant rule already bracketed.
"""
struct MeasureStore
    by_gain::Dict{Tuple{Float64,Int},Int}      # (rounded gain, start variant) -> row index
    rows::Vector{Any}
    phase::Vector{Int8}
end
MeasureStore() = MeasureStore(Dict{Tuple{Float64,Int},Int}(), Any[], Int8[])

gkey(g::Real) = round(Float64(g), sigdigits = 12)

"""
    at(st, g, variant = 0) -> row

The stored measurement at a gain. Defaults to variant 0, the canonical start: the main path never
looks at retest rows, so adding a retest cannot change where a bisection lands.
"""
at(st::MeasureStore, g::Real, variant::Integer = 0) = st.rows[st.by_gain[(gkey(g), Int(variant))]]

main_rows(st::MeasureStore) = [i for i in eachindex(st.rows) if st.rows[i].variant == 0]

function measure!(st::MeasureStore, cfg::Q2ConfigV3, rnn, W0, useed::Integer, g::Real,
                  phase::Int8; variant::Integer = 0)
    k = (gkey(g), Int(variant))
    if haskey(st.by_gain, k)
        return st.rows[st.by_gain[k]]
    end
    m = measure_mle(cfg, rnn, W0, useed, Float64(k[1]); variant = variant)
    push!(st.rows, m); push!(st.phase, phase)
    st.by_gain[k] = length(st.rows)
    return m
end

n_evals(st::MeasureStore) = length(st.rows)

# =====================================================================================
# The resolved-sign rule
# =====================================================================================

"""
    sign3(m, thrfun) -> Int

Three-way sign of one measurement: `+1` chaotic, `-1` orderly, `0` UNRESOLVED.

`thrfun(m)` returns the threshold for that measurement, so it may depend on the measurement itself
-- which is how the `se_boot` variant works (`max(se_mult*se_boot, se_floor)`), its threshold being
a per-gain quantity rather than a constant.
"""
function sign3(m, thrfun)
    t = thrfun(m)
    (isfinite(m.mle) && isfinite(t)) || return 0
    return m.mle > t ? 1 : (m.mle < -t ? -1 : 0)
end

const_thr(cfg::Q2ConfigV3) = m -> cfg.mle_threshold
seboot_thr(cfg::Q2ConfigV3) = m -> (isfinite(m.se_boot) ?
                                    max(cfg.se_mult * m.se_boot, cfg.se_floor) : cfg.se_floor)

"""
    interp_crossing_log(ma, mb) -> Float64

Where the exponent would cross zero between two bracketing measurements, interpolated linearly in
`mle` on a LOG gain axis -- the ladder is geometric, so log is the spacing the probes were actually
placed on. Matches study 3's `first_resolved_crossing`, so the two are comparable.
"""
function interp_crossing_log(ma, mb)
    t = mb.mle == ma.mle ? 0.5 : -ma.mle / (mb.mle - ma.mle)
    t = clamp(t, 0.0, 1.0)
    return exp(log(ma.g) + t * (log(mb.g) - log(ma.g)))
end

"""
    bracket_onset(st, cfg, rnn, W0, useed, g_eig, ladder_gains, thrfun, phase) -> NamedTuple

Locate chaos onset for one unit under one threshold rule.

Four phases: measure the ladder, extend it until BOTH signs are resolved somewhere, classify on the
LADDER ONLY, then bisect the two predicates.

Classification is deliberately restricted to the ladder (plus extensions). Bisection midpoints can
reveal extra sign changes; if those fed the exclusion rule, exclusion would become path-dependent
and irreproducible, and would no longer be comparable with study 3's 7/1350. The full-path count is
kept as `n_sign_changes_all`, a diagnostic only.
"""
function bracket_onset(st::MeasureStore, cfg::Q2ConfigV3, rnn, W0, useed::Integer,
                       g_eig::Float64, ladder_gains::Vector{Float64}, thrfun, phase::Int8)
    G = copy(ladder_gains)
    M = Any[measure!(st, cfg, rnn, W0, useed, g, PHASE_LADDER) for g in G]

    # --- phase 2: extensions. The conditions DIFFER from v2's, which extended on all(<=0): under
    # the resolved rule a ladder whose bottom is entirely UNRESOLVED also needs extending down.
    n_ext = 0
    while n_ext < cfg.bisect_max_extensions && !any(m -> sign3(m, thrfun) == 1, M)
        g = 2 * G[end]
        push!(G, g); push!(M, measure!(st, cfg, rnn, W0, useed, g, PHASE_EXTENSION)); n_ext += 1
    end
    while n_ext < cfg.bisect_max_extensions && !any(m -> sign3(m, thrfun) == -1, M)
        g = G[1] / 2
        pushfirst!(G, g); pushfirst!(M, measure!(st, cfg, rnn, W0, useed, g, PHASE_EXTENSION))
        n_ext += 1
    end

    S = [sign3(m, thrfun) for m in M]
    R = findall(!=(0), S)
    n_unresolved = count(==(0), S)
    has_pos = any(==(1), S)
    has_neg = any(==(-1), S)
    n_sign_changes = length(R) < 2 ? 0 : count(k -> S[R[k]] != S[R[k + 1]], 1:(length(R) - 1))

    base = (n_resolved = length(R), n_unresolved = n_unresolved,
            has_resolved_pos = has_pos, has_resolved_neg = has_neg,
            n_sign_changes = n_sign_changes, n_extensions = n_ext,
            g_minus = NaN, g_plus = NaN, g_star = NaN, g_mid = NaN, g_cross_interp = NaN,
            band_width = NaN, interval_source = "none", slope_local = NaN,
            se_at_gminus = NaN, se_at_gplus = NaN, thr_over_se = NaN,
            hit_maxiter = false, bisect_iters = 0, reason = "",
            retest_g1 = NaN, retest_g2 = NaN)

    has_pos || return merge(base, (reason = "no_resolved_positive",))
    has_neg || return merge(base, (reason = "no_resolved_negative",))
    if n_sign_changes > 1
        # The SECOND flip is the offending one -- the first is the onset crossing itself. Hand its
        # two gains back so the caller can ask whether they disagree only because of the start.
        flips = [j for j in 1:(length(R) - 1) if S[R[j]] != S[R[j + 1]]]
        j = flips[2]
        return merge(base, (reason = "non_monotone",
                            retest_g1 = G[R[j]], retest_g2 = G[R[j + 1]]))
    end

    k = findfirst(j -> S[R[j]] == -1 && S[R[j + 1]] == 1, 1:(length(R) - 1))
    k === nothing && return merge(base, (reason = "no_resolved_positive",))
    ia, ib = R[k], R[k + 1]
    a0, b0 = G[ia], G[ib]
    g_cross = interp_crossing_log(M[ia], M[ib])

    # --- phase 4: interval-splitting bisection on two separately-monotone predicates.
    # g_minus in [lo_m, hi_m], g_plus in [lo_p, hi_p]. An UNRESOLVED midpoint is informative for
    # BOTH -- it proves g_minus < mid < g_plus -- so the search never stalls, which is the whole
    # reason this works where bisecting toward mle = 0 cannot.
    lo_m, hi_m = a0, b0
    lo_p, hi_p = a0, b0
    tol_floor = cfg.bisect_rel_tol * g_eig
    iters = 0
    hit_max = false
    inconsistent = false
    bad_g1, bad_g2 = NaN, NaN

    while true
        # The tolerance is a fraction of the INNER gap -- the stretch now KNOWN to be unresolved
        # (lo_p - hi_m) -- not of the outer bracket (hi_p - lo_m).
        #
        # This is the difference between bisecting and not bisecting at all. lo_m only rises on a
        # resolved-negative and hi_p only falls on a resolved-positive, so while midpoints keep
        # coming back unresolved the OUTER bracket never shrinks. Keying the tolerance to it means
        # tol stays at band_frac x (the original ladder bracket) forever, both endpoints clear it
        # after ~2 halvings, and g_minus/g_plus are returned still sitting on the ladder probes.
        # The pilot showed exactly that: bands of 17-34% of g*, repeating values like
        # sqrt(1.05*1.20) = 1.1225 across unrelated networks, against a true band of ~1%.
        #
        # The inner gap starts at <= 0 (so the outer bracket is the fallback) and GROWS as
        # unresolved midpoints accumulate, converging on the true band from below. Keying tol to
        # it adapts: a genuinely wide unresolved region stops early, a narrow one bisects down to
        # the rel_tol floor.
        inner = lo_p - hi_m
        bw = inner > 0 ? inner : (hi_p - lo_m)
        tol = max(tol_floor, cfg.band_frac * bw)
        done_m = (hi_m - lo_m) <= tol
        done_p = (hi_p - lo_p) <= tol
        (done_m && done_p) && break
        if iters >= cfg.bisect_maxiter
            hit_max = true
            break
        end
        pick_m = !done_m && (done_p || (hi_m - lo_m) >= (hi_p - lo_p))
        mid = pick_m ? sqrt(lo_m * hi_m) : sqrt(lo_p * hi_p)
        (mid <= lo_m || mid >= hi_p) && break          # geometric midpoint collapsed numerically
        mm = measure!(st, cfg, rnn, W0, useed, mid, phase)
        s = sign3(mm, thrfun)
        iters += 1
        if s == -1
            # A resolved-negative above a gain already known not to be resolved-negative is a
            # contradiction: the predicate is not monotone, i.e. hidden non-monotonicity. Taking
            # the last bracket anyway would manufacture a tight band out of noise.
            if mid > hi_m
                inconsistent = true; bad_g1, bad_g2 = hi_m, mid; break
            end
            lo_m = max(lo_m, mid); lo_p = max(lo_p, mid)
        elseif s == 1
            if mid < lo_p
                inconsistent = true; bad_g1, bad_g2 = mid, lo_p; break
            end
            hi_p = min(hi_p, mid); hi_m = min(hi_m, mid)
        else
            hi_m = min(hi_m, mid); lo_p = max(lo_p, mid)
        end
    end

    inconsistent && return merge(base, (reason = "bisect_inconsistent", bisect_iters = iters,
                                        retest_g1 = bad_g1, retest_g2 = bad_g2))

    g_minus, g_plus = lo_m, hi_p
    band = g_plus - g_minus
    mA = at(st, g_minus)
    mB = at(st, g_plus)
    slope = (mB.mle - mA.mle) / (g_plus - g_minus)
    se_max = maximum(x -> isfinite(x) ? x : 0.0, (mA.se_boot, mB.se_boot))
    thr_here = max(thrfun(mA), thrfun(mB))

    # WHY is the band this wide? Two quite different causes, and the distinction matters when
    # reading the uncertainty figure:
    #   threshold_limited  the band is the real transition window -- g*_eig up to chaos onset,
    #                      with lambda ~ 0 throughout. Making acc_T larger will NOT shrink it
    #                      (verified: 4x accumulation moves the plateau values not at all).
    #   tolerance_limited  the true band is narrower than bisect_rel_tol*g_eig, so what is
    #                      reported is just how hard we chose to look. NOT a sharply-defined onset.
    src = band <= 1.05 * tol_floor ? "tolerance_limited" : "threshold_limited"

    # ONSET IS g_plus, not the midpoint of the band.
    #
    # The pilot settled this empirically. lambda(g) does not cross zero sharply: it rises to ~0
    # from BELOW at g*_eig and then hugs zero (at about -5e-5) across 10-30% of the gain axis
    # before climbing. That plateau is real -- at 4x accumulation the error bar falls 4x while the
    # plateau values do not move, a fixed start reproduces it, and the state is nowhere saturated.
    #
    # So throughout [g_minus, g_plus] the exponent is <= 0 and the network is NOT chaotic. The
    # geometric midpoint would place "chaos onset" inside a region that is measurably not chaotic.
    # g_plus -- the lowest gain where lambda is resolvably positive -- is the only one of the three
    # candidates that is actually an onset of chaos. (It also tracks study 3's published numbers to
    # 1.2%, where the midpoint sits 6.5% below them.)
    #
    # [g_minus, g_plus] is therefore NOT an error bar. g_minus has median ~0.9925*g*_eig, i.e.
    # g*_eig itself, so the band runs from the eigenvalue instability to true chaos onset: it is
    # the TRANSITION WINDOW, and its width is a result rather than an uncertainty.
    return merge(base, (g_minus = g_minus, g_plus = g_plus,
                        g_star = g_plus, g_mid = sqrt(g_minus * g_plus),
                        g_cross_interp = g_cross,
                        band_width = band, interval_source = src, slope_local = slope,
                        se_at_gminus = mA.se_boot, se_at_gplus = mB.se_boot,
                        thr_over_se = se_max > 0 ? thr_here / se_max : Inf,
                        hit_maxiter = hit_max, bisect_iters = iters,
                        reason = hit_max ? "hit_maxiter" : ""))
end

"""
    start_split_retest(st, cfg, rnn, W0, useed, res, thrfun) -> NamedTuple

Ask whether a flip-back is a property of the GAIN or of the STARTING STATE.

With one start per unit (`start_seed_for`), a measured lambda(g) curve is a curve: every point is
the same network released from the same place, so a sign that goes back on itself is a statement
about gain. That is not quite the whole story -- a network with two attractors can be carried from
one to the other by a large enough change in gain -- so a surviving flip-back is still ambiguous,
and this resolves it directly rather than by assumption.

The two gains that caused the flip are re-measured from `n_retest_starts` further starting states.
If the resolved signs at one gain disagree with each other, that gain's behaviour depends on where
the trajectory began and the unit is reported as `start_multistable`. If every start agrees, the
flip is in the gain and the original reason (`non_monotone` / `bisect_inconsistent`) stands.

Retest measurements are stored under `variant >= 1` and are invisible to everything else: no
bisection, no ladder, no diagnostic reads them. Adding or removing the retest therefore cannot
move a single reported onset.
"""
function start_split_retest(st::MeasureStore, cfg::Q2ConfigV3, rnn, W0, useed::Integer, res,
                            thrfun)
    gs = Float64[g for g in (res.retest_g1, res.retest_g2) if isfinite(g) && g > 0]
    isempty(gs) && return (tested = false, split = false, detail = "")

    split = false
    parts = String[]
    for g in gs
        signs = Int[]
        for v in 0:cfg.n_retest_starts
            push!(signs, sign3(measure!(st, cfg, rnn, W0, useed, g, PHASE_RETEST; variant = v),
                               thrfun))
        end
        # Unresolved starts abstain here exactly as they do everywhere else: a start that cannot
        # tell us the sign is not evidence that the starts disagree.
        r = filter(!=(0), signs)
        dis = length(r) >= 2 && !all(==(r[1]), r)
        split |= dis
        push!(parts, string(round(g, sigdigits = 6), ":",
                            join(map(x -> x > 0 ? "+" : (x < 0 ? "-" : "0"), signs))))
    end
    return (tested = true, split = split, detail = join(parts, ";"))
end

"""
    exclusion_of(cfg, res) -> (Bool, String)

Whether a bracketing result is excluded, and why. `EXCLUSION_PRIORITY` fixes the reported reason
when several apply, so the stacked figure's categories stay disjoint.
"""
function exclusion_of(cfg::Q2ConfigV3, res)
    r = res.reason
    isempty(r) && return (false, "")
    (r == "non_monotone"        && !cfg.exclude_non_monotone) && return (false, "")
    (r == "bisect_inconsistent" && !cfg.exclude_inconsistent) && return (false, "")
    # start_multistable is always an exclusion: onset is not a single number for such a unit.
    r == "start_multistable" && return (true, r)
    ((r == "no_resolved_positive" || r == "no_resolved_negative") && !cfg.exclude_no_crossing) &&
        return (false, "")
    return (true, r)
end

# =====================================================================================
# One unit
# =====================================================================================

"""
    unit_row(...) -> NamedTuple

The single constructor for a `units.csv` row.

`CSV.write(...; append=true)` does NOT validate the header: it writes whatever fields the
NamedTuple has, in whatever order, with whatever types. A conditional field or a `get(d, k, NaN)`
default that yields `Int` on one unit and `Float64` on another silently produces a ragged file. So
every row is built here, with every field present and explicitly typed, and no branching.
"""
function unit_row(; alpha, realization, seed, rho_W0, g_star_eig, g_star_eigenmass, eigenmass_p,
                    pri, sec, cfg::Q2ConfigV3, excluded, exclusion_reason,
                    excluded_sb, exclusion_reason_sb, mle_se, n_sign_changes_all, n_ev, secs,
                    split_tested, split_found, split_detail)
    gm = Float64(pri.g_star)
    return (alpha = Float64(alpha), realization = Int(realization), seed = Int(seed),
            rho_W0 = Float64(rho_W0),
            g_star_eig = Float64(g_star_eig), g_star_eigenmass = Float64(g_star_eigenmass),
            eigenmass_p = Float64(eigenmass_p),
            # --- v2-compatible core ---
            g_star_mle = gm,
            delta = gm - Float64(g_star_eig), ratio = gm / Float64(g_star_eig),
            delta_mass = gm - Float64(g_star_eigenmass),
            ratio_mass = gm / Float64(g_star_eigenmass),
            not_mono = Bool(pri.n_sign_changes > 1),
            n_sign_changes = Int(pri.n_sign_changes),
            mle_se = Float64(mle_se),
            bisect_iters = Int(pri.bisect_iters), n_extensions = Int(pri.n_extensions),
            # --- the band ---
            g_minus = Float64(pri.g_minus), g_plus = Float64(pri.g_plus),
            g_star_mle_midpoint = Float64(pri.g_mid),
            band_width = Float64(pri.band_width),
            band_frac_of_gstar = Float64(pri.band_width / gm),
            interval_source = String(pri.interval_source),
            slope_local = Float64(pri.slope_local),
            se_boot_at_gminus = Float64(pri.se_at_gminus),
            se_boot_at_gplus = Float64(pri.se_at_gplus),
            thr_over_se = Float64(pri.thr_over_se),
            g_cross_interp = Float64(pri.g_cross_interp),
            # --- ladder bookkeeping ---
            n_resolved = Int(pri.n_resolved), n_unresolved = Int(pri.n_unresolved),
            has_resolved_pos = Bool(pri.has_resolved_pos),
            has_resolved_neg = Bool(pri.has_resolved_neg),
            n_sign_changes_all = Int(n_sign_changes_all),
            hit_maxiter = Bool(pri.hit_maxiter),
            excluded = Bool(excluded), exclusion_reason = String(exclusion_reason),
            # --- start-split retest (see start_split_retest) ---
            start_split_tested = Bool(split_tested), start_split = Bool(split_found),
            start_split_detail = String(split_detail),
            # --- the se_boot variant ---
            g_star_mle_seboot = Float64(sec.g_star),
            g_minus_seboot = Float64(sec.g_minus), g_plus_seboot = Float64(sec.g_plus),
            band_width_seboot = Float64(sec.band_width),
            g_star_mle_midpoint_seboot = Float64(sec.g_mid),
            delta_seboot = Float64(sec.g_star) - Float64(g_star_eig),
            ratio_seboot = Float64(sec.g_star) / Float64(g_star_eig),
            not_mono_seboot = Bool(sec.n_sign_changes > 1),
            excluded_seboot = Bool(excluded_sb),
            exclusion_reason_seboot = String(exclusion_reason_sb),
            # --- provenance ---
            mle_threshold = Float64(cfg.mle_threshold), acc_T = Int(cfg.mle_acc_T),
            n_evals = Int(n_ev), secs = Float64(secs))
end

const NULL_BRACKET = (n_resolved = 0, n_unresolved = 0, has_resolved_pos = false,
                      has_resolved_neg = false, n_sign_changes = 0, n_extensions = 0,
                      g_minus = NaN, g_plus = NaN, g_star = NaN, g_mid = NaN, g_cross_interp = NaN,
                      band_width = NaN, interval_source = "none", slope_local = NaN,
                      se_at_gminus = NaN, se_at_gplus = NaN, thr_over_se = NaN,
                      hit_maxiter = false, bisect_iters = 0, reason = "not_run",
                      retest_g1 = NaN, retest_g2 = NaN)

"""
    run_unit(cfg, alpha, r, seed, rho_ref) -> (row, eig_rows, abs_evs, store, pri, sec)

One network, end to end: eigenvalues, then chaos onset under the constant rule and (if
`dual_rule`) under the `se_boot` rule, sharing every evaluation.

`rho_ref` is v2's published spectral radius for this unit, or `NaN`. When finite it is asserted to
1e-10 -- the guard against the `master_seed` trap, which would otherwise swap in 1350 different
networks with nothing to signal it.
"""
function run_unit(cfg::Q2ConfigV3, alpha::Float64, r::Int, seed::Integer, rho_ref::Float64;
                  rnn = draw_W0(cfg, alpha, seed))
    t_unit = time()
    abs_evs = abs.(eigvals(Matrix(rnn.W)))
    rho = maximum(abs_evs)

    if isfinite(rho_ref) && abs(rho - rho_ref) > 1e-10
        error("unit (alpha=$alpha, r=$r): rho=$rho disagrees with v2's $rho_ref by " *
              "$(abs(rho - rho_ref)). The networks are NOT v2's -- check master_seed " *
              "(must be $(MASTER_SEED)) and N (must be $(cfg.N)).")
    end

    g_star_eig = 1 / rho
    g_star_mass = g_star_eigenmass_of(abs_evs, cfg.eigenmass_p)

    eig_rows = [(alpha = alpha, realization = r, g = g, n_eig_outside = n_eig_outside(abs_evs, g))
                for g in eigen_gain_grid(cfg, g_star_eig)]

    W0 = copy(rnn.W)                       # pristine; measure_mle rescales from this, never in place
    ladder = sort(g_star_eig .* cfg.bisect_probe_factors)
    st = MeasureStore()

    pri = bracket_onset(st, cfg, rnn, W0, seed, g_star_eig, ladder, const_thr(cfg), PHASE_BISECT)
    sec = cfg.dual_rule ?
          bracket_onset(st, cfg, rnn, W0, seed, g_star_eig, ladder, seboot_thr(cfg), PHASE_SEBOOT) :
          NULL_BRACKET

    # A flip-back under the constant rule is ambiguous between a window in gain and a network
    # with two attractors. Resolve it by measurement, not by assumption, and only where it occurs.
    split = (tested = false, split = false, detail = "")
    if cfg.retest_start_split && (pri.reason == "non_monotone" ||
                                  pri.reason == "bisect_inconsistent")
        split = start_split_retest(st, cfg, rnn, W0, seed, pri, const_thr(cfg))
        split.split && (pri = merge(pri, (reason = "start_multistable",)))
    end

    excl, why = exclusion_of(cfg, pri)
    excl_sb, why_sb = exclusion_of(cfg, sec)

    # Diagnostic only: the full measured path can show sign changes the ladder does not. It must
    # NOT feed the exclusion rule, or exclusion becomes path-dependent (see bracket_onset).
    mi = main_rows(st)
    ordv = mi[sortperm([st.rows[i].g for i in mi])]
    Sall = [sign3(st.rows[i], const_thr(cfg)) for i in ordv]
    Rall = findall(!=(0), Sall)
    n_sc_all = length(Rall) < 2 ? 0 : count(k -> Sall[Rall[k]] != Sall[Rall[k + 1]],
                                            1:(length(Rall) - 1))

    lad = [at(st, g) for g in ladder]
    row = unit_row(; alpha, realization = r, seed, rho_W0 = rho, g_star_eig,
                   g_star_eigenmass = g_star_mass, eigenmass_p = cfg.eigenmass_p,
                   pri, sec, cfg, excluded = excl, exclusion_reason = why,
                   excluded_sb = excl_sb, exclusion_reason_sb = why_sb,
                   mle_se = _med_or([m.mle_se for m in lad if isfinite(m.mle_se)], NaN),
                   n_sign_changes_all = n_sc_all, n_ev = n_evals(st), secs = time() - t_unit,
                   split_tested = split.tested, split_found = split.split,
                   split_detail = split.detail)

    return row, eig_rows, abs_evs, st, pri, sec
end


# =====================================================================================
# The sweep
# =====================================================================================

function _atomic_write_json(path::String, obj)
    tmp = path * ".tmp"
    open(tmp, "w") do io; JSON.print(io, obj); end
    mv(tmp, path; force = true)
end

"""
    load_v2_rhos(path) -> Dict{Tuple{Float64,Int},Float64}

v2's published spectral radii, for the per-unit identity assertion. Missing file => empty dict and
the check is skipped (with a warning), so v3 still runs on a machine without the v2 results.
"""
function load_v2_rhos(path::String)
    out = Dict{Tuple{Float64,Int},Float64}()
    isfile(path) || return out
    df = CSV.read(path, DataFrame)
    for row in eachrow(df)
        out[(Float64(row.alpha), Int(row.realization))] = Float64(row.rho_W0)
    end
    return out
end

"""
    run_sweep_v3(cfg; resume_dir = nothing) -> NamedTuple

Thread over units, append rows under one lock, checkpoint to `state.json`, resume by unit key.

The resume guard is the one thing here that v2 lacks: `state.json` carries a fingerprint of every
field that changes what is measured, and a resume into a directory whose fingerprint differs is
REFUSED. Without it a smoke run at a different `acc_T` or threshold silently passes for finished
work.
"""
function run_sweep_v3(cfg::Q2ConfigV3; resume_dir::Union{String,Nothing} = nothing,
                      build_rnn = nothing)
    validate(cfg)
    outdir = resume_dir === nothing ?
             joinpath(cfg.output_root, "q2v3_" * Dates.format(now(), "yyyymmddTHHMMSS")) :
             resume_dir
    mkpath(outdir)
    probedir = joinpath(outdir, "probes"); cfg.save_probes && mkpath(probedir)

    units_path = joinpath(outdir, "units.csv")
    eig_path   = joinpath(outdir, "eigen_curve.csv")
    state_path = joinpath(outdir, "state.json")

    fp = config_fingerprint(cfg)
    state = isfile(state_path) ? JSON.parsefile(state_path) : Dict{String,Any}()
    if haskey(state, "fingerprint") && state["fingerprint"] != fp
        error("refusing to resume $outdir: its state.json fingerprint $(state["fingerprint"]) " *
              "differs from this config's $fp. A resume must not mix measurement settings.")
    end
    state["fingerprint"] = fp

    prov = Dict("git_sha" => (try readchomp(`git rev-parse HEAD`) catch; "unknown" end),
                "julia_version" => string(VERSION), "hostname" => gethostname(),
                "nthreads" => Threads.nthreads(), "started_at" => string(now()))
    _atomic_write_json(joinpath(outdir, "config.json"),
                       Dict("config" => to_dict(cfg), "provenance" => prov, "version" => "v3",
                            "fingerprint" => fp, "record_every" => record_every_for(cfg),
                            "total_T" => total_T(cfg)))

    rho_ref = cfg.verify_against_v2 ? load_v2_rhos(cfg.v2_units_csv) : Dict{Tuple{Float64,Int},Float64}()
    if cfg.verify_against_v2 && isempty(rho_ref)
        @warn "v2 units.csv not found at $(cfg.v2_units_csv); skipping the network-identity check"
    end

    # realization-major, so an interrupted run still has even alpha coverage
    units = [(a, r) for r in 1:cfg.n_realizations for a in cfg.alphas]
    lk = ReentrantLock()
    done = Threads.Atomic{Int}(0)
    total = length(units)

    Threads.@threads for ui in eachindex(units)
        alpha, r = units[ui]
        ukey = "$(alpha)|$(r)"
        if haskey(state, ukey)
            Threads.atomic_add!(done, 1)
            continue
        end
        try
            seed = unit_seed(cfg, alpha, r)
            ref = get(rho_ref, (Float64(alpha), Int(r)), NaN)
            row, eig_rows, abs_evs, st, pri, sec =
                build_rnn === nothing ?
                run_unit(cfg, Float64(alpha), Int(r), seed, ref) :
                run_unit(cfg, Float64(alpha), Int(r), seed, ref;
                         rnn = build_rnn(Float64(alpha), seed))

            # Every row, retests included, so the raw record is complete. `all_variant` says
            # which start each came from; variant 0 alone reproduces the main path exactly.
            ordv = sortperm([(st.rows[i].g, st.rows[i].variant) for i in eachindex(st.rows)])
            gains  = Float64[st.rows[i].g        for i in ordv]
            mles   = Float64[st.rows[i].mle      for i in ordv]
            sebs   = Float64[st.rows[i].se_boot  for i in ordv]
            mses   = Float64[st.rows[i].mle_se   for i in ordv]
            nblk   = Int64[  st.rows[i].n_blocks_used for i in ordv]
            sseeds = Float64[Float64(st.rows[i].start_seed) for i in ordv]
            phases = Int8[   st.phase[i]         for i in ordv]
            varis  = Int8[   Int8(st.rows[i].variant) for i in ordv]
            ladder_gains = sort(row.g_star_eig .* cfg.bisect_probe_factors)
            lad_idx = [st.by_gain[(gkey(g), 0)] for g in ladder_gains]

            lock(lk) do
                CSV.write(units_path, DataFrame([row]); append = isfile(units_path))
                CSV.write(eig_path, DataFrame(eig_rows); append = isfile(eig_path))
                if cfg.save_probes
                    # v2's three keys keep their v2 meanings so study 3's and v2's readers still
                    # work; everything else is additive. NPZ cannot hold string arrays, so `phase`
                    # is Int8 (1 ladder, 2 extension, 3 bisect, 4 se_boot pass).
                    npzwrite(joinpath(probedir, "probe_a$(alpha)_r$(r).npz"),
                             Dict("probe_gains" => Float64[st.rows[i].g for i in lad_idx],
                                  "probe_mles"  => Float64[st.rows[i].mle for i in lad_idx],
                                  "probe_ses"   => Float64[st.rows[i].mle_se for i in lad_idx],
                                  "all_gains" => gains, "all_mles" => mles,
                                  "all_se_boot" => sebs, "all_mle_se" => mses,
                                  "all_n_blocks" => nblk, "all_start_seeds" => sseeds,
                                  "all_variant" => varis,
                                  "all_phase" => phases,
                                  "abs_eigs" => abs_evs))
                end
                state[ukey] = Dict("status" => "done", "elapsed_s" => row.secs,
                                   "n_evals" => row.n_evals, "excluded" => row.excluded,
                                   "reason" => row.exclusion_reason)
                _atomic_write_json(state_path, state)
            end
        catch e
            lock(lk) do
                state["err|$ukey"] = sprint(showerror, e)
                _atomic_write_json(state_path, state)
            end
            @warn "unit failed" alpha r exception = e
        end
        n = Threads.atomic_add!(done, 1) + 1
        (n % 10 == 0 || n == total) && @info "progress" unit = "$n/$total"
    end

    units_df = isfile(units_path) ? CSV.read(units_path, DataFrame) : DataFrame()
    @info "sweep finished" outdir rows = nrow(units_df)
    return (; outdir, units = units_df, config = cfg)
end

"""
    resolved_crossing(gains, mles, thr) -> (g_cross, n_sign_changes, n_unresolved, has_pos)

The resolved-sign crossing on a FIXED set of measurements, with no simulation.

This is the pure-function twin of `bracket_onset`'s classification phase, and a direct port of
study 3's `first_resolved_crossing` (s3_threshold/src/analyze_s3.py:94-119). It exists so
`verify.jl` can replay v3's rule over v2's 1350 saved probe ladders and diff against the Python
numbers -- the check that proves every study-3 figure and this sweep speak about the same rule.

`thr` may be a scalar or a per-point vector (the se_boot variant's threshold is per-gain).
"""
function resolved_crossing(gains::AbstractVector, mles::AbstractVector, thr)
    o = sortperm(collect(gains))
    g = collect(gains)[o]; m = collect(mles)[o]
    t = thr isa Number ? fill(Float64(thr), length(m)) : collect(thr)[o]
    s = [(!isfinite(m[i]) ? 0 : (m[i] > t[i] ? 1 : (m[i] < -t[i] ? -1 : 0))) for i in eachindex(m)]
    R = findall(!=(0), s)
    n_unres = count(==(0), s)
    n_cross = length(R) < 2 ? 0 : count(k -> s[R[k]] != s[R[k + 1]], 1:(length(R) - 1))
    has_pos = any(==(1), s)
    for k in 1:(length(R) - 1)
        if s[R[k]] == -1 && s[R[k + 1]] == 1
            ia, ib = R[k], R[k + 1]
            tt = m[ib] == m[ia] ? 0.5 : clamp(-m[ia] / (m[ib] - m[ia]), 0.0, 1.0)
            return (exp(log(g[ia]) + tt * (log(g[ib]) - log(g[ia]))), n_cross, n_unres, has_pos)
        end
    end
    return (NaN, n_cross, n_unres, has_pos)
end
