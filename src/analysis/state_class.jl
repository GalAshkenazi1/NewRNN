# What KIND of state a recording holds, as distinct from how big it is.
#
# "Collapsed" has been doing two jobs and hiding the difference. A network that relaxes to
# x = 0 and a network that climbs to a saturated fixed point both have near-zero variance,
# so every variance-threshold test lumps them together -- but they are different dynamics
# and only one of them is an absence of dynamics.
#
# The case that forced this: alpha=1.5, realization 1 at its own g*_MLE rung. 2824 of 3000
# neurons sit at a constant value, one pinned at exactly 1.0, and the per-neuron variance
# is 2e-5. The network is not dead, it is STOPPED. One outlier eigenvalue (rho = 4.55
# against 2.6 for its siblings) destabilizes the origin at a very low gain, but along a
# single direction, which saturates tanh and lands on a fixed point instead of going
# chaotic. Its g*_MLE then measures where THAT fixed point destabilizes, not the origin --
# a different quantity, measured correctly, and worth being able to see.
#
# The discriminator is a ratio, not a threshold on variance. A frozen state has motion that
# is negligible AGAINST ITS OWN OFFSET; a live state near zero has a small variance but a
# smaller mean. Comparing the two energies is scale-free, which a bare var_tol is not.

"""
    classify_state(X; var_tol = 1e-8, frozen_ratio = 1e-3, tail = 0.1)
        -> (class, class_code, mean_energy, var_energy, motion_ratio, n_offset, max_abs_mean,
            drift_ratio, frac_saturated)

Classify an N x T trajectory as `:dead`, `:frozen` or `:live`.

- `:dead`   nothing is happening and nothing has happened: both energies below `var_tol`.
- `:frozen` the state is pinned at a non-zero fixed point: `var_energy` is below
            `frozen_ratio` of `mean_energy`.
- `:live`   the state moves.

`class_code` is 0/1/2 in that order, because the metric tables hold Float64 and a symbol
cannot be stored there. `drift_ratio` is the variance of the last `tail` of the recording
over that of the first, so a state still settling can be told from one that has settled
(~1.0 means stationary over the window).
"""
function classify_state(X::AbstractMatrix; var_tol::Real = 1e-8,
                        frozen_ratio::Real = 1e-3, tail::Real = 0.1)
    N, T = size(X)
    m = vec(mean(X, dims = 2))
    v = vec(var(X, dims = 2))
    mean_energy = mean(abs2, m)
    var_energy  = mean(v)

    k = max(1, round(Int, tail * T))
    head = mean(var(view(X, :, 1:k), dims = 2))
    drift = head > 0 ? mean(var(view(X, :, (T - k + 1):T), dims = 2)) / head : NaN

    class = if mean_energy < var_tol && var_energy < var_tol
        :dead
    elseif var_energy < frozen_ratio * mean_energy
        :frozen
    else
        :live
    end

    return (class = class, class_code = Dict(:dead => 0, :frozen => 1, :live => 2)[class],
            mean_energy = mean_energy, var_energy = var_energy,
            motion_ratio = mean_energy > 0 ? var_energy / mean_energy : Inf,
            n_offset = count(>(0.01), abs.(m)), max_abs_mean = maximum(abs, m),
            drift_ratio = drift, frac_saturated = mean(>(0.99), abs.(X)))
end
