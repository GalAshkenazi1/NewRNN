# subsets.jl — nested random subsets of a recorded trajectory, and the three dimensionality
# metrics evaluated on each.
#
# The subset design is "nested within repeats": per realization we draw `n_repeats` independent
# permutations of 1:N, and within each permutation the subsets are the NESTED prefixes
# perm[1:M] for every M in the grid. Consecutive M therefore share neurons, which mirrors a
# recording that grows (you add electrodes to a probe you already have) and gives a smooth
# within-permutation D(M) curve; the repeats then average over which neurons were picked.
#
# Two consequences shape the code here:
#   1. After permuting the rows ONCE per repeat, every M is a contiguous prefix `Xp[1:M, :]`,
#      so each subset is a cheap view. The archived research-old/subsampling/src/subsample.jl
#      instead materialized `traj_full[idx, :]` per (M, group), which churned badly at large M.
#   2. At M = N every permutation yields the same subset, so the participation ratio is
#      identical across repeats and is computed once (see `run_unit`). Only SVCA genuinely
#      varies there, through its internal A/B neuron split.

"""
    permute_rows!(Xp, X, perm) -> Xp

Gather the rows of `X` into `Xp` in the order given by `perm`. Both buffers are caller-owned and
reused across units, so this allocates nothing.
"""
function permute_rows!(Xp::AbstractMatrix, X::AbstractMatrix, perm::AbstractVector{Int})
    @inbounds for (i, p) in enumerate(perm)
        @views Xp[i, :] .= X[p, :]
    end
    return Xp
end

"""
    pr_metrics(X, cfg) -> NamedTuple

Participation ratio of the subset `X`, naive and split-block, for every kind in `cfg.pr_kinds`.

The split-block estimator is primary. The naive PR is biased low because the sample `sum(lambda^2)`
is inflated by finite-sample eigenvalue spread, and that bias **grows with M**, so it bends D(M)
downward -- an artifact that looks exactly like the result we are trying to measure. Both are
recorded so the gap between them is visible per point rather than assumed small.

PR is invariant under row permutation, so at M = N it is identical across repeats; `run_unit`
exploits that by computing it once.
"""
function pr_metrics(X::AbstractMatrix{Float64}, cfg)
    out = Dict{Symbol,Any}()
    for kind in cfg.pr_kinds
        naive = compute_participation_ratio(X; kind = kind)
        sb    = compute_pr_split_block(X; gap = cfg.pr_gap, kind = kind,
                                       n_pairs = cfg.pr_n_pairs)
        out[Symbol(:pr_, kind)]            = naive.pr
        out[Symbol(:pr_, kind, :_sb)]      = sb.pr
        out[Symbol(:pr_, kind, :_sb_nbad)] = sb.n_bad
        out[Symbol(:collapsed_, kind)]     = naive.collapsed || sb.collapsed
        out[Symbol(:n_dropped_, kind)]     = naive.n_dropped
    end
    return NamedTuple(k => out[k] for k in sort!(collect(keys(out))))
end

"""
    svca_metrics(X, M, cfg, rng) -> NamedTuple

The two SVCA metrics for subset `X`, or `missing`s below their validity floors.

Returns `missing` rather than a number below a floor, so an invalid measurement can never be
silently averaged into a D(M) curve:

- **90% component count** needs `M >= m_floor_explained`: SVCA splits the subset in half, so a
  small subset yields too few components for a 90% threshold to mean anything.
- **log-log slope** needs `M >= m_floor_slope` and is fit over a **fixed** `k` range at every M
  (SVCA-4). A free `k_max` grows with M and makes the slope drift with M even when the PR is flat,
  which is the documented defect in the archived D(M) results.
"""
function svca_metrics(X::AbstractMatrix{Float64}, M::Int, cfg, rng::AbstractRNG)
    out = Dict{Symbol,Any}()
    if M < cfg.m_floor_explained
        for k in (:svca_ev_n, :svca_n_pos, :svca_slope, :svca_slope_r2, :svca_slope_np,
                  :svca_slope_full, :svca_slope_full_kmax)
            out[k] = missing
        end
        out[:svca_collapsed] = missing
        return NamedTuple(k => out[k] for k in sort!(collect(keys(out))))
    end

    R  = compute_svca_spectrum(X; n_split_rounds = cfg.svca_n_split_rounds,
                               block_len = cfg.svca_block_len, rng = rng)
    ev = svca_explained_var(R; threshold = cfg.svca_threshold)
    out[:svca_ev_n]      = ev.n
    out[:svca_collapsed] = ev.collapsed
    out[:svca_n_pos]     = count(>(0), R)

    if M >= cfg.m_floor_slope
        fit = svca_log_log_fit(R; k_min = 1, k_max = cfg.slope_k_max)
        out[:svca_slope]    = fit.slope
        out[:svca_slope_r2] = fit.r2
        out[:svca_slope_np] = fit.n_points
    else
        out[:svca_slope], out[:svca_slope_r2], out[:svca_slope_np] = missing, missing, missing
    end

    # Full-range slope, for reference ONLY: its k_max grows with M, so it is not comparable
    # across M. Never plot this as a D(M) curve.
    full = svca_log_log_fit(R; k_min = 1, k_max = nothing)
    out[:svca_slope_full]      = full.slope
    out[:svca_slope_full_kmax] = full.k_max
    return NamedTuple(k => out[k] for k in sort!(collect(keys(out))))
end
