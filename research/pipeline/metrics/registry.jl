# The metric registry: what can be computed from a recorded trajectory, and what cannot.
#
# A metric is a pure function of (X, params) returning a NamedTuple of scalars. Registering
# it here is the whole cost of adding one -- the runner then computes it over any dataset,
# at any M, with no change to the runner and no change to the output schema.
#
# `requires` is the part that carries weight. It is not bookkeeping:
#
#   :trajectory  the metric is a function of X alone, so it can be computed from a file,
#                years later, by someone who never ran the simulation.
#
#   :network     the metric needs W and the tangent dynamics. The Lyapunov exponent is the
#                example: it co-evolves a basis through J = diag(phi'(x_t)) W, so it needs
#                the Jacobian at every step, not the states the Jacobian acted on. Saving X
#                does not make it recomputable -- only re-simulating does.
#
# Writing that down is the point. Without it the obvious-looking question "can I get lambda
# off these recordings?" has to be re-derived by each person who asks it, and the
# recordings make the wrong answer look plausible.

using HeavyRNN, Statistics, Random

struct Metric
    name::Symbol
    requires::Symbol                  # :trajectory | :network
    params::NamedTuple
    fn::Function                      # (X, params, ctx) -> NamedTuple{..., Real}
    doc::String
end

# `ctx` carries (rec_id, M, repeat). Only one kind of metric needs it, and that one needs
# it badly: SVCA draws a RANDOM neuron split, so without a seed tied to the cell being
# computed, the same metric on the same file returns a different number every run -- which
# would make a stored metric table something you cannot check, only re-trust.
metric_rng(ctx, tag::Symbol) =
    MersenneTwister(hash((ctx.rec_id, ctx.M, ctx.repeat, tag)) % typemax(Int32))

const REGISTRY = Dict{Symbol,Metric}()

function register!(m::Metric)
    haskey(REGISTRY, m.name) && error("metric $(m.name) is already registered")
    m.requires in (:trajectory, :network) ||
        error("requires must be :trajectory or :network, got $(m.requires)")
    REGISTRY[m.name] = m
    return m
end

metric(name::Symbol) = get(REGISTRY, name) do
    error("no metric $name. Registered: $(sort(collect(keys(REGISTRY))))")
end

"Flatten a metric's NamedTuple result into (quantity, value) pairs, Float64 throughout."
function flatten_result(nt::NamedTuple)
    out = Pair{String,Float64}[]
    for (k, v) in pairs(nt)
        if v isa Bool
            push!(out, string(k) => v ? 1.0 : 0.0)
        elseif v === missing || v === nothing
            push!(out, string(k) => NaN)
        elseif v isa Real
            push!(out, string(k) => Float64(v))
        elseif v isa AbstractVector && eltype(v) <: Real
            # Per-scale quantities (MPE) land as one row each, named by their scale.
            for (i, x) in enumerate(v)
                push!(out, string(k, "_", i) => Float64(x))
            end
        end
        # Anything else (the scales vector itself, flags already covered) is skipped: the
        # table holds numbers that mean something on their own.
    end
    return out
end

# =====================================================================================
# Tier :trajectory -- computable from a stored X
# =====================================================================================

# What kind of state, not how big it is. Separates a network that relaxed to x = 0 from one
# that climbed to a saturated fixed point -- a distinction every variance threshold erases.
# Cheap (two reductions over X), so it is worth having on every recording.
register!(Metric(:state_class, :trajectory, (var_tol = 1e-8, frozen_ratio = 1e-3, tail = 0.1),
    (X, p, ctx) -> begin
        r = classify_state(X; var_tol = p.var_tol, frozen_ratio = p.frozen_ratio,
                           tail = p.tail)
        (class_code = r.class_code, mean_energy = r.mean_energy,
         var_energy = r.var_energy, motion_ratio = r.motion_ratio,
         n_offset = r.n_offset, max_abs_mean = r.max_abs_mean,
         drift_ratio = r.drift_ratio, frac_saturated = r.frac_saturated)
    end,
    "dead / frozen / live as class_code 0 / 1 / 2, with the energies the call was made on"))

register!(Metric(:pr_cov, :trajectory, (kind = :cov, var_tol = 1e-8),
    (X, p, ctx) -> compute_participation_ratio(X; kind = p.kind, var_tol = p.var_tol),
    "Participation ratio of the covariance. Scales with how unevenly variance is spread " *
    "across neurons, so it is NOT the same quantity as the correlation PR below -- the " *
    "gap between them is the per-neuron variance unevenness, and that gap is itself a signal."))

register!(Metric(:pr_pear, :trajectory, (kind = :pear, var_tol = 1e-8),
    (X, p, ctx) -> compute_participation_ratio(X; kind = p.kind, var_tol = p.var_tol),
    "Participation ratio of the correlation matrix: variance unevenness divided out."))

register!(Metric(:pr_split_block_cov, :trajectory, (kind = :cov, gap = 100, n_pairs = 2, var_tol = 1e-8),
    (X, p, ctx) -> compute_pr_split_block(X; gap = p.gap, kind = p.kind,
                                     n_pairs = p.n_pairs, var_tol = p.var_tol),
    "Bias-reduced covariance PR, tr(C1)tr(C2)/tr(C1 C2) across separated time blocks. " *
    "Assumes stationarity -- check drift_var_ratio in the index before trusting it."))

register!(Metric(:pr_split_block_pear, :trajectory, (kind = :pear, gap = 100, n_pairs = 2, var_tol = 1e-8),
    (X, p, ctx) -> compute_pr_split_block(X; gap = p.gap, kind = p.kind,
                                     n_pairs = p.n_pairs, var_tol = p.var_tol),
    "Bias-reduced correlation PR."))

register!(Metric(:t_eff, :trajectory, (;),
    (X, p, ctx) -> estimate_T_eff(X),
    "Effective number of independent samples, T / median integrated autocorrelation time. " *
    "O(neurons x lags), so pass a row subsample for large M."))

register!(Metric(:svca, :trajectory, (threshold = 0.9, block_len = 50, n_split_rounds = 1,
                                      k_min = 1, k_max = 32),
    function (X, p, ctx)
        R = compute_svca_spectrum(Matrix{Float64}(X);
                                  n_split_rounds = p.n_split_rounds, block_len = p.block_len,
                                  rng = metric_rng(ctx, :svca))
        ev = svca_explained_var(R; threshold = p.threshold)
        # k_max is PINNED, not derived from the spectrum length. A fit range that grows
        # with M measures the range as much as the spectrum, which is the SVCA-4 bug.
        kmax = min(p.k_max, length(R))
        fit = kmax >= p.k_min + 1 ?
              svca_log_log_fit(R; k_min = p.k_min, k_max = kmax, min_n_points = 2) :
              (slope = NaN, r2 = NaN, n_points = 0, k_min = p.k_min, k_max = kmax)
        return (n_reliable = ev.n === missing ? NaN : Float64(ev.n),
                collapsed = ev.collapsed, slope = fit.slope, r2 = fit.r2,
                n_points = fit.n_points)
    end,
    "Shared-variance dimensionality: components reliable on held-out time, and the " *
    "log-log slope of the reliable spectrum over a FIXED k range."))

register!(Metric(:mpe, :trajectory, (m = 3, tau = 1),
    (X, p, ctx) -> begin
        r = compute_multiscale_permutation_entropy(X; m = p.m, tau = p.tau)
        (mpe = r.mpe, mpe_mf = r.mpe_mf, collapsed = r.collapsed)
    end,
    "Multiscale permutation entropy, averaged over neurons, one value per scale. " *
    "The only metric here that is defined on a single neuron."))

register!(Metric(:pe_sd, :trajectory, (m = 3, tau = 1),
    (X, p, ctx) -> begin
        r = compute_pe_diversity(X; m = p.m, tau = p.tau)
        (pe_sd = r.pe_sd, pe_sd_c4 = r.pe_sd_c4, mean_pe = r.mean_pe, collapsed = r.collapsed)
    end,
    "Spread of permutation entropy ACROSS neurons, per scale. Predicted to widen as the " *
    "weight tail gets heavier, which would make it a tail readout needing neither all N " *
    "neurons nor the tangent dynamics."))

register!(Metric(:rqa, :trajectory, (rr_target = 0.05, max_points = 2000, theiler = 0),
    (X, p, ctx) -> compute_rqa_entropy(X; rr_target = p.rr_target,
                                  max_points = p.max_points, theiler = p.theiler),
    "Recurrence quantification: line-length entropy, recurrence rate, determinism, " *
    "longest line. Read det and l_max alongside entr -- entr alone does not separate " *
    "periodic from chaotic."))

register!(Metric(:entropy_all, :trajectory, (m = 3, tau = 1, rr_target = 0.05, max_points = 2000),
    (X, p, ctx) -> begin
        r = compute_entropy_metrics(X; m = p.m, tau = p.tau,
                                    rr_target = p.rr_target, max_points = p.max_points)
        (mpe = r.mpe, mpe_mf = r.mpe_mf, pe_sd_c4 = r.pe_sd_c4, rqa_entr = r.rqa_entr,
         collapsed = r.collapsed, n_dropped = r.n_dropped, n_active = r.n_active)
    end,
    "All three entropy families in one pass, with silent neurons dropped once. Agrees " *
    "exactly with the three above; use it when computing all of them."))

# ---- scale-dependent dimensionality (Recanatesi et al. 2022) ------------------------
#
# These two return a CURVE, not a number, and the radii that curve is sampled at are
# derived from the data -- a ball of a fixed radius means nothing across recordings whose
# diameters differ by 40x. So the stored quantity is the curve on a log grid of `n_r`
# points spanning that recording's OWN limits, plus `r_min` and `r_max`, which makes the
# absolute radii recoverable as r_k = r_min * (r_max/r_min)^((k-1)/(n_r-1)). This is the
# normalized scale axis the paper itself uses for neural data (Figure 4, "equalized
# log-scale"), and it is what makes index k comparable from one recording to the next.
#
# Read `r_max/r_min` before reading the curve. On a high-dimensional cloud the distances
# concentrate, so the range over which sdPR is even defined shrinks as M grows: measured on
# this corpus it is 0.18 decades at M = 64 and 0.05 at M = 1024. A "scale-dependent"
# quantity measured over a twentieth of a decade is one number with error bars, not a curve.

register!(Metric(:sdpr, :trajectory, (n_r = 16, n_centers = 100, n_min = 0),
    (X, p, ctx) -> begin
        r = compute_sdPR(X, p.n_r, p.n_centers; n_min = p.n_min,
                         rng = metric_rng(ctx, :sdpr))
        (d_pr = r.d_PR, d_pr_sem = r.d_PR_sem, n_points = r.n_points,
         # the r -> 0 limit as ONE number, with the evidence that it IS a limit
         d_pr_limit = r.limit, d_pr_limit_drift = r.limit_drift,
         d_pr_limit_r2 = r.limit_r2, d_pr_limit_r_lo = r.limit_r_lo,
         d_pr_limit_r_hi = r.limit_r_hi, d_pr_limit_n = r.limit_n,
         r_min = r.r_min, r_max = r.r_max, n_min = r.n_min, collapsed = r.collapsed)
    end,
    "Scale-dependent participation ratio: PR of the local covariance in a ball of radius " *
    "r, averaged over n_centers points, on a log grid between this recording's own " *
    "r_min and r_max. n_min defaults to M+1 (the rank condition) -- below that PR is " *
    "capped by the ball occupancy and measures the sampling, not the geometry. " *
    "d_pr_limit is D_PR(r -> 0) -- the correlation dimension by Eq. 2.3 -- read off the " *
    "lowest radii rather than slope-fitted, since D_PR is already a dimension at each r. " *
    "d_pr_limit_drift is its change per decade of r divided by the value: near zero means " *
    "a real limit, large means D_PR is still climbing and there is no scaling region, in " *
    "which case d_pr_limit is only where the window stopped."))

register!(Metric(:corr_dim, :trajectory,
    (n_r = 32, n_min_pairs = 300, theiler = 50, c_max = 0.1, n_fit = 8),
    (X, p, ctx) -> begin
        r = compute_correlation_dim(X, p.n_r; n_min_pairs = p.n_min_pairs,
                                    theiler = p.theiler, c_max = p.c_max, n_fit = p.n_fit,
                                    rng = metric_rng(ctx, :corr_dim))
        (d_corr = r.D_corr, c_int = r.C, r_min = r.r_min, r_max = r.r_max,
         collapsed = r.collapsed,
         # the r -> 0 limit as ONE number, with everything needed to judge it
         d_corr_slope = r.slope, d_corr_slope_r2 = r.slope_r2,
         d_corr_slope_r_lo = r.slope_r_lo, d_corr_slope_r_hi = r.slope_r_hi,
         d_corr_slope_n = r.slope_n, n_pairs = r.n_pairs)
    end,
    "Scale-dependent correlation dimension, dlog C(r)/dlog r, on a log grid between " *
    "r_min and r_max. theiler = 50 drops pairs closer than 50 steps in time: consecutive " *
    "samples are close because time is continuous, not because the attractor is dense " *
    "there, and counting them flattens the curve. Set theiler = 0 to match the paper. " *
    "d_corr_slope is the single-number correlation dimension: the log-log slope of C(r) " *
    "over the lowest n_fit radii that hold n_min_pairs pairs and sit below c_max, i.e. " *
    "measured but not yet saturating. It is reported with d_corr_slope_r2 (straightness " *
    "of that fit), d_corr_slope_r_lo/_r_hi (the window) and d_corr_slope_n (radii used); " *
    "the slope alone is not interpretable and none of the four should be read apart."))

# =====================================================================================
# Tier :network -- NOT computable from a stored X, and deliberately not registered
# =====================================================================================
#
# extract_lyapunov_spectrum, compute_mle, compute_lyapunov_dimension (via a spectrum) and
# compute_trajectory_divergence all belong here. They are absent rather than stubbed
# because registering them would require this layer to rebuild W from (alpha, N, seed),
# and the seeding convention that makes a rebuild bit-identical lives in each study's own
# draw_W0 -- not in the package. Wiring that up means lifting draw_W0 into HeavyRNN and
# checking the rebuilt rho(W0) against the rho recorded in results/data/<corpus>/index.csv, which is a
# contained job but not this one.
#
# Until then: lambda comes from Q2, by re-simulating. Asking the runner for it gets an
# error that says so.
