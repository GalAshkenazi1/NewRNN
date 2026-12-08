# families.jl — the landmark sweep's view of a weight family.
#
# The weight laws themselves, the kernel cache, the seed salt and `build_family_rnn` all live
# in the package (src/weight_families.jl) rather than here, deliberately: the RECORDING sweep
# in studies/q1_dimensionality/v2_autonomous/ has to rebuild byte-identical networks from the
# same seeds, and two copies of the dispatch would eventually disagree about what a name means.
# This file holds only what is specific to measuring landmarks.
#
# The measurement is Q2 v3's, included rather than copied: `measure_mle`, `bracket_onset`,
# `exclusion_of` and `extract_lyapunov_spectrum` never see a distribution parameter, only a
# matrix. The Levy half of the comparison this study exists to make comes out of that same
# code, and a comparison wants ONE procedure, not two that drifted apart.
#
# ONE RUN = ONE FAMILY. `Q2ConfigV3.alphas` carries the family's single shape parameter --
# alpha for Levy, sigma for log-normal, the mixing weight c for the spatial sums -- so v3's
# resume keys, `units.csv` schema and cost model all work untouched. Which parameter it is is
# recorded in the run's own `family.json`.

include(joinpath(@__DIR__, "..", "..", "q2_critical_gain", "v3", "src", "q2.jl"))

"Families this study measures. `levy` is excluded: v3's own run.jl already does it."
const FAMILIES = [f for f in FAMILY_NAMES if f != "levy"]

"""
    make_build_rnn(family, N, opts) -> (param, seed) -> RNN

The `build_rnn` hook `run_sweep_v3` calls in place of `draw_W0`. Validates the sheet geometry
once, up front, rather than once per unit inside the thread pool.
"""
function make_build_rnn(family::AbstractString, N::Int, opts)
    needs_sheet(family) && opts.side^2 != N &&
        error("family $family needs side^2 == N, but side=$(opts.side) gives " *
              "$(opts.side^2) and N=$N")
    return (param::Float64, seed::Integer) ->
        build_family_rnn(family, N, param, seed;
                         side = opts.side, lambda = opts.lambda, sigma = opts.sigma,
                         lambda2 = opts.lambda2, degree = opts.degree,
                         exc_frac = opts.exc_frac)
end
