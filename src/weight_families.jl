# weight_families.jl — Weight laws beyond the symmetric alpha-stable family.
#
# Three families, added 2026-12-03, to ask whether the gap between the two landmarks
# (g*_eig = 1/rho and the chaos onset g*_MLE) is a property of heavy tails or of random
# matrices in general:
#
#   1. signed log-normal         -- magnitudes exp(sigma*z), independent +/-1 signs
#   2. W_gauss     + W_spatial   -- a 55x55 periodic sheet with exp(-r/lambda) coupling
#   3. W_lognormal + W_spatial
#
# Everything here returns the SAME in-place contract the existing samplers use,
# `f!(W::AbstractMatrix, N::Int, g::Float64)` (see src/types.jl:181-192), so `RNN`,
# `set_gain!`, the Lyapunov code and the whole metric layer need no changes: none of them
# has ever seen a distribution parameter, only a matrix.
#
# SCALE IS IRRELEVANT AND THAT IS LOAD-BEARING. Every gain in this project is measured
# relative to g*_eig = 1/rho(W0), and both landmarks scale as 1/c under W0 -> c*W0, so
# their RATIO is scale-invariant. That is the only reason families with no common absolute
# scale can be compared at all. The g/sqrt(N) convention below is therefore chosen for
# numerical comfort (rho stays O(1)), not because the value means anything.

# ===== Signed log-normal =====

"""
    make_signed_lognormal_sampler(sigma) -> Function

Weights whose MAGNITUDES are log-normal and whose signs are independent fair coins:
`W = (g/sqrt(N)) * s * exp(sigma*z - sigma^2)` with `s = +/-1` and `z ~ N(0,1)`.

The magnitude is the biologically measured quantity -- Song et al. (2005) and
Buzsaki & Mizuseki (2014) report log-normal EPSP *amplitudes* -- and the sign is what makes
the family usable here. A strictly positive W has one huge real outlier eigenvalue (about the
row sum), so above g*_eig the network saturates to a frozen uniform state instead of going
chaotic and there is no g*_MLE to find. Independent signs put the mean back at zero and leave
a bulk spectrum.

`exp(sigma*z)` has mean-square `exp(2*sigma^2)`, hence rms `exp(sigma^2)`; dividing by that
constant makes the entries unit-rms ANALYTICALLY, matching how `make_gaussian_sampler` uses a
closed-form `g/sqrt(N)` rather than rescaling on the realised draw. Normalising on the draw
would make W a function of more than its seed.

`sigma` is this family's analogue of alpha: it tunes tail heaviness continuously, and a
log-normal with large sigma behaves heavy-tailed at finite N despite having finite variance.
At `sigma -> 0` the entries become Rademacher (+/-1), not Gaussian -- a different law with the
same circular-law radius.
"""
function make_signed_lognormal_sampler(sigma::Real)
    sigma > 0 || error("sigma must be > 0, got $sigma")
    s = float(sigma)
    rms = exp(s^2)                      # rms of exp(s*z); see docstring

    function signed_lognormal_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        scale = g / (sqrt(N) * rms)
        randn!(W)                        # z, in place
        signs = rand(length(W))          # batched upfront, as in make_symmetric_stable_sampler
        @inbounds @simd for i in eachindex(W)
            W[i] = scale * ifelse(signs[i] < 0.5, -1.0, 1.0) * exp(s * W[i])
        end
    end
    return signed_lognormal_sampler!
end

# ===== Distance-based structure on a square sheet =====

"""
    spatial_kernel(side, lambda; periodic = true) -> Matrix{Float64}

The `side^2 x side^2` coupling matrix of neurons on a `side x side` sheet, with
`K[i,j] ∝ exp(-r_ij / lambda)`, zero diagonal, and unit rms.

`r` is the Euclidean distance on the grid, by default under the minimum-image convention,
i.e. the sheet is a TORUS. Periodic boundaries are not a detail: with open boundaries a corner
neuron has a quarter of the neighbours an interior one has, so "distance-dependent coupling"
would be confounded with "edge neurons are weakly driven", and the leading eigenvector would
be an artefact of the boundary.

THE RESULT IS SYMMETRIC, and that is forced, not chosen: `r_ij = r_ji`, so any deterministic
function of distance gives `K = K'`. A symmetric matrix has a real spectrum and cannot produce
chaos, so this kernel is never a family on its own -- it is only ever added to a random matrix,
which is where the chaos comes from. What it does contribute is structure in the leading
eigenvectors, which is the thing being tested.

The spectrum is known exactly and cheaply when `periodic`: K is block-circulant, so its
eigenvalues are the 2D DFT of its first row. At `side = 55, lambda = 1` that gives
`rho = 5.507` before normalisation, with the second-largest modulus at `5.386` -- the top mode
is NOT strongly isolated, which is what keeps the sum from collapsing onto a single saturating
uniform mode. `test/runtests.jl` checks the built matrix against that transform.
"""
function spatial_kernel(side::Int, lambda::Real; periodic::Bool = true)
    side >= 2 || error("side must be >= 2, got $side")
    lambda > 0 || error("lambda must be > 0, got $lambda")
    N = side * side
    lam = float(lambda)

    xs = [div(i - 1, side) for i in 1:N]
    ys = [rem(i - 1, side) for i in 1:N]

    K = Matrix{Float64}(undef, N, N)
    @inbounds for j in 1:N
        xj, yj = xs[j], ys[j]
        for i in 1:N
            dx = abs(xs[i] - xj)
            dy = abs(ys[i] - yj)
            if periodic
                dx = min(dx, side - dx)
                dy = min(dy, side - dy)
            end
            K[i, j] = exp(-sqrt(float(dx * dx + dy * dy)) / lam)
        end
        K[j, j] = 0.0                    # no self-connection: exp(0) = 1 would be the
    end                                  # largest entry in the matrix, a self-coupling
                                         # stronger than any synapse
    K ./= sqrt(mean(abs2, K))            # unit rms, so mixing weights mean what they say
    return K
end

"""
    make_spatial_sum_sampler(base_sampler!, K; c = 0.5) -> Function

A random matrix plus a deterministic distance kernel, mixed at EQUAL MEAN-SQUARE:

    W = (g/sqrt(N)) * ( sqrt(1-c) * R + sqrt(c) * K )

with `R` the base sampler's output at unit rms and `K` a unit-rms `spatial_kernel`. `c` is then
exactly the fraction of mean-square -- of synaptic weight budget -- carried by the structured
part. The cross term vanishes in expectation because `R` has zero mean and `K` is deterministic,
so the total stays unit rms for any `c`.

WHY MEAN-SQUARE AND NOT SPECTRAL RADIUS. Normalising both parts to rho = 1 and mixing 50/50
sounds like the neutral choice and is not: measured on the real 55x55 kernel it puts 3.2% of
the variance in the spatial part at lambda = 1, and 0.4% at lambda = 3. The kernel's power sits
in a handful of modes, so its rho is large relative to its Frobenius norm, and "half spatial"
by radius is in fact almost pure noise with a faint correction. Equal mean-square is the
convention under which `c` is readable.

The base sampler is invoked as `base_sampler!(W, N, sqrt(N))`, which makes its own internal
`g/sqrt(N)` equal 1 and so yields unit rms without introducing a second scaling convention.

`K` is captured, never rebuilt: it is 73 MB at N = 3025 and this closure runs inside
`Threads.@threads`. Build one kernel per (side, lambda) and share it across every realization.
"""
function make_spatial_sum_sampler(base_sampler!, K::AbstractMatrix; c::Real = 0.5)
    0 <= c <= 1 || error("c must be in [0,1], got $c")
    size(K, 1) == size(K, 2) || error("K must be square, got $(size(K))")
    Nk = size(K, 1)
    w_rand = sqrt(1 - float(c))
    w_spat = sqrt(float(c))

    function spatial_sum_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        N == Nk || error("kernel was built for N = $Nk but the network has N = $N; " *
                         "the sheet's side^2 must equal N")
        length(W) == length(K) || error("W and K differ in size")
        base_sampler!(W, N, sqrt(float(N)))        # unit rms, in place
        scale = g / sqrt(N)
        @inbounds @simd for i in eachindex(W)
            W[i] = scale * (w_rand * W[i] + w_spat * K[i])
        end
    end
    return spatial_sum_sampler!
end

# ===== Naming the families, so the two studies dispatch the same way =====
#
# The landmark sweep (studies/weight_families/) and the recording sweep
# (studies/q1_dimensionality/v2_autonomous/) must build byte-identical networks from the same
# seed, or the recordings are of networks whose landmarks were never measured. The only way to
# guarantee that is one definition of what each name means, here, used by both.

const FAMILY_NAMES = ["levy", "gauss", "lognormal", "gauss_plus_spatial",
                      "lognormal_plus_spatial"]

"Families whose shape parameter is the spatial decay length, and which need `side^2 == N`."
is_spatial_family(family::AbstractString) = endswith(String(family), "_plus_spatial")

"""
    seed_salt_for(family) -> Int

Keeps families that share a shape-parameter VALUE off each other's RNG stream: log-normal
sigma=1.0 and Levy alpha=1.0 would otherwise hash to the same unit seed. `"levy"` salts to 0 by
construction, so every seed measured before weight families existed is unchanged.
"""
seed_salt_for(family::AbstractString) =
    String(family) == "levy" ? 0 : Int(hash(String(family)) % typemax(Int32))

# One kernel per (side, lambda), shared: it is 73 MB at N = 3025, identical for every
# realization, and the builders below run inside `Threads.@threads`.
const _KERNEL_CACHE = Dict{Tuple{Int,Float64},Matrix{Float64}}()
const _KERNEL_LOCK = ReentrantLock()

kernel_for(side::Int, lambda::Real) =
    lock(_KERNEL_LOCK) do
        get!(() -> spatial_kernel(side, float(lambda)), _KERNEL_CACHE, (side, float(lambda)))
    end

"""
    family_sampler(family, param; side = 55, lambda = 1.0, sigma = 1.0) -> f!(W, N, g)

The in-place sampler for one weight family at one value of its single shape parameter:
alpha for `levy`, sigma for `lognormal`, the mixing weight c for the two spatial sums, and
nothing for `gauss`.

C IS THE SPATIAL FAMILIES' AXIS, not lambda, and that is a measured decision. At N = 3025,
lambda = 1 the sum has a chaos onset only for c <~ 0.05: past that the structured mode owns
the spectrum, the network locks into a saturated spatial pattern above g*_eig, and the MLE
peaks just below zero and then falls away, so there is no g*_MLE to find. Inside the usable
band the leading eigenvector is still clearly spatial (nearest-neighbour correlation 0.46 at
c = 0.032, 0.63 at c = 0.05, against -0.002 for a pure Gaussian). c is therefore the
interesting knob and lambda is held fixed.

The keywords are what is held FIXED while the parameter sweeps. `sigma` applies only to
`lognormal_plus_spatial`, which pins the tail at one value rather than sweeping it alongside
the structure: varying two mechanisms at once makes a null result uninterpretable.

NOTE: the recording store's path token is built from (family, param), so a second `lambda`
at the same c would collide with the first. Adding one means putting lambda in the token.
"""
function family_sampler(family::AbstractString, param::Real;
                        side::Int = 55, lambda::Real = 1.0, sigma::Real = 1.0)
    f = String(family)
    f == "levy"      && return make_symmetric_stable_sampler(float(param))
    f == "gauss"     && return make_gaussian_sampler()
    f == "lognormal" && return make_signed_lognormal_sampler(param)
    f == "gauss_plus_spatial" &&
        return make_spatial_sum_sampler(make_gaussian_sampler(),
                                        kernel_for(side, lambda); c = param)
    f == "lognormal_plus_spatial" &&
        return make_spatial_sum_sampler(make_signed_lognormal_sampler(sigma),
                                        kernel_for(side, lambda); c = param)
    error("unknown family $(repr(f)); have: $(join(FAMILY_NAMES, ", "))")
end

"""
    build_family_rnn(family, N, param, seed; side, lambda, sigma) -> RNN

One realization's unit-gain W0. Every gain is reached later by `set_gain!`, never by redrawing.

`Random.seed!` stays INSIDE this function: Julia's default RNG is a `TaskLocalRNG`, so seeding
is task-local and race-free under `@threads`, and the samplers take no RNG argument. A
`@threads` task may run several loop iterations, so the per-call re-seed is load-bearing.
"""
function build_family_rnn(family::AbstractString, N::Int, param::Real, seed::Integer;
                          side::Int = 55, lambda::Real = 1.0, sigma::Real = 1.0)
    if is_spatial_family(family) && side^2 != N
        error("family $family needs side^2 == N, but side=$side gives $(side^2) and N=$N")
    end
    f! = family_sampler(family, param; side = side, lambda = lambda, sigma = sigma)
    Random.seed!(seed)
    return RNN(N, 1.0, f!, tanh)
end
