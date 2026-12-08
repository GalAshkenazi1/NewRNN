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
    lambda > 0 || error("lambda must be > 0, got $lambda")
    D = torus_distances(side; periodic = periodic)
    K = exp.(.-D ./ float(lambda))
    @inbounds for j in axes(K, 2)
        K[j, j] = 0.0                    # no self-connection: exp(0) = 1 would be the
    end                                  # largest entry in the matrix, a self-coupling
                                         # stronger than any synapse
    K ./= sqrt(mean(abs2, K))            # unit rms, so mixing weights mean what they say
    return K
end

"""
    torus_distances(side; periodic = true) -> Matrix{Float64}

The `side^2 x side^2` matrix of Euclidean distances between neurons on a `side x side`
sheet, under the minimum-image convention when `periodic`.

Factored out because four constructions now need the same geometry -- the exponential
kernel, the difference-of-exponentials kernel, the sparse connection probability and the
multiplicative modulation -- and they must agree on it exactly or "the same sheet" is not
the same sheet. Cached by `distances_for`.
"""
function torus_distances(side::Int; periodic::Bool = true)
    side >= 2 || error("side must be >= 2, got $side")
    N = side * side
    xs = [div(i - 1, side) for i in 1:N]
    ys = [rem(i - 1, side) for i in 1:N]
    D = Matrix{Float64}(undef, N, N)
    @inbounds for j in 1:N
        xj, yj = xs[j], ys[j]
        for i in 1:N
            dx = abs(xs[i] - xj)
            dy = abs(ys[i] - yj)
            if periodic
                dx = min(dx, side - dx)
                dy = min(dy, side - dy)
            end
            D[i, j] = sqrt(float(dx * dx + dy * dy))
        end
    end
    return D
end

"""
    dog_kernel(side, lambda1, lambda2; periodic = true) -> Matrix{Float64}

Centre-surround ("Mexican hat") coupling: `exp(-r/lambda1) - A*exp(-r/lambda2)` with
`lambda2 > lambda1` and `A` set so **every row sums to exactly zero**, then zero diagonal
and unit rms.

WHY ZERO ROW SUM IS THE POINT. `spatial_kernel`'s largest eigenvalue is its k = 0 mode --
the row sum -- and it dominates: measured at side = 55, lambda = 1 the spectrum is 303.9,
297.3, 297.3, so the uniform mode sets rho and the usable mixing weight is only c <~ 0.05
before the structured term owns the spectrum. Removing that mode is what buys room on the
c axis. A DoG removes it by construction and, unlike subtracting the mean, also moves the
PEAK of the transform to a nonzero wavevector, so the leading eigenvector is a spatial wave
of definite wavelength rather than the longest one available. (Mean-subtraction alone would
drop rho only 2.2% here, because a short-ranged kernel has a broad transform and k = 0
barely stands out.)

`A` IS EXACT, not fitted: on a torus every row is a translation of every other, so the two
sums `S1 = sum_j exp(-r_ij/lambda1)` and `S2 = sum_j exp(-r_ij/lambda2)` do not depend on
`i`, and `A = S1/S2` zeroes all of them at once. With open boundaries that is false and the
kernel is built periodic for the same reason `spatial_kernel` is.
"""
function dog_kernel(side::Int, lambda1::Real, lambda2::Real; periodic::Bool = true)
    (lambda1 > 0 && lambda2 > 0) || error("lambdas must be > 0, got $lambda1, $lambda2")
    lambda2 > lambda1 ||
        error("need lambda2 > lambda1 (surround wider than centre), got $lambda1, $lambda2")
    D = torus_distances(side; periodic = periodic)
    centre   = exp.(.-D ./ float(lambda1))
    surround = exp.(.-D ./ float(lambda2))
    @inbounds for j in axes(D, 2)
        centre[j, j] = 0.0
        surround[j, j] = 0.0
    end
    A = sum(view(centre, 1, :)) / sum(view(surround, 1, :))
    K = centre .- A .* surround
    K ./= sqrt(mean(abs2, K))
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

# ===== Sparse, binary, Dale's law =====

"""
    make_sparse_dale_sampler(lambda; side, degree = 50.0, exc_frac = 0.8, periodic = true)

A sparse BINARY connectome on the sheet, obeying Dale's law: a connection either exists or
it does not, its probability decays with distance, and each neuron is excitatory or
inhibitory for **all** of its outgoing connections.

    A_ij ~ Bernoulli(p_ij),   p_ij = p0_i * exp(-r_ij / lambda),   A_ii = 0
    W_ij = s_j * w_j * A_ij

The sign is carried by `j`, the PREsynaptic neuron, i.e. by the COLUMN -- that is what
Dale's law says, and it is why the sign cannot be drawn per entry the way
`make_signed_lognormal_sampler` does.

TWO NORMALISATIONS, BOTH FORCED.

`p0_i` is set so the expected in-degree is `degree` at every lambda:
`p0_i = degree / sum_j exp(-r_ij/lambda)`, capped so no probability exceeds 1. Without it,
sweeping lambda would sweep the number of connections at the same time as their reach, and
no result could be attributed to either.

The weights are set for EXACT balance rather than approximate: with `n_I` inhibitory and
`n_E` excitatory neurons, `w_E = 1` and `w_I = n_E / n_I`, so `sum_j s_j w_j = 0` exactly
and the mean entry vanishes identically rather than to within a draw. This matters more
than it looks: a nonzero mean puts a real outlier near `N * mean` at the top of the
spectrum, and a network with an isolated real leading eigenvalue saturates above g*_eig
into a frozen state instead of going chaotic, so there is no g*_MLE to find. It is the same
failure a strictly positive W has, which is why the log-normal family carries signs.

The rms is analytic, not measured on the draw (the convention everywhere here): with
`sum_j p_ij = degree` by construction, `mean(W^2) = degree * <w^2> / N` where
`<w^2> = (n_E + n_I * w_I^2) / N`. Normalising by a realised draw would make W a function
of more than its seed.

`lambda` is this family's swept axis; `degree` and `exc_frac` are held fixed.
"""
function make_sparse_dale_sampler(lambda::Real; side::Int, degree::Real = 50.0,
                                  exc_frac::Real = 0.8, periodic::Bool = true)
    lambda > 0 || error("lambda must be > 0, got $lambda")
    degree > 0 || error("degree must be > 0, got $degree")
    0 < exc_frac < 1 || error("exc_frac must lie in (0,1), got $exc_frac")

    D = distances_for(side; periodic = periodic)
    Nk = size(D, 1)
    reach = exp.(.-D ./ float(lambda))
    @inbounds for j in 1:Nk
        reach[j, j] = 0.0                      # no autapses
    end
    # Per-row p0 so every neuron expects exactly `degree` inputs. `p0 = degree/sum(row)`
    # is only correct while no probability saturates; at small lambda the nearest
    # neighbours want p > 1, the cap removes that excess, and the achieved degree falls
    # short -- measured 18.9 instead of 50 at lambda = 0.5. Sweeping lambda would then be
    # sweeping connection COUNT at the same time as reach, which is the one confound this
    # normalisation exists to prevent. So solve for p0 instead:
    #     sum_j min(p0 * reach_ij, 1) = degree
    # whose left side rises monotonically in p0, making bisection exact and cheap.
    P = similar(reach)
    @inbounds for i in 1:Nk
        row = view(reach, i, :)
        achieved(p0) = sum(min(p0 * x, 1.0) for x in row)
        if achieved(Inf) < degree
            error("degree $degree is unreachable at lambda = $lambda on a $(side)x$(side) " *
                  "sheet: even p = 1 everywhere gives only $(achieved(Inf)) inputs")
        end
        lo, hi = 0.0, float(degree) / sum(row)
        while achieved(hi) < degree; hi *= 2; end
        for _ in 1:80                       # bisection to machine precision on p0
            mid = 0.5 * (lo + hi)
            achieved(mid) < degree ? (lo = mid) : (hi = mid)
        end
        p0 = 0.5 * (lo + hi)
        for j in 1:Nk
            P[i, j] = min(p0 * row[j], 1.0)
        end
    end
    # how much of the structure the cap flattened: at p = 1 a connection is deterministic,
    # so a large value here means the "sparse random graph" is really a solid disc.
    sat_frac = count(>=(1.0), P) / length(P)

    n_I = max(1, round(Int, Nk * (1 - float(exc_frac))))
    n_E = Nk - n_I
    w_I = n_E / n_I                            # exact balance: n_E*1 - n_I*w_I = 0
    rms = sqrt((n_E + n_I * w_I^2) / Nk * float(degree) / Nk)

    sat_frac > 0.5 && @warn "sparse_dale: most connection probabilities are saturated at 1; the graph is nearly deterministic" lambda=lambda degree=degree sat_frac=sat_frac

    function sparse_dale_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        N == Nk || error("sparse_dale was built for N = $Nk but the network has N = $N; " *
                         "the sheet's side^2 must equal N")
        # which neurons are inhibitory: a random subset of EXACTLY n_I, so the balance is
        # not left to a binomial draw
        perm = randperm(N)
        sw = Vector{Float64}(undef, N)
        @inbounds for k in 1:N
            sw[perm[k]] = k <= n_I ? -w_I : 1.0
        end
        scale = g / (sqrt(N) * rms)
        @inbounds for j in 1:N, i in 1:N
            W[i, j] = rand() < P[i, j] ? scale * sw[j] : 0.0
        end
        return W
    end
    return sparse_dale_sampler!
end

# ===== Multiplicative: distance modulates the VARIANCE of a random connection =====

"""
    make_mult_spatial_sampler(base_sampler!, lambda; side, periodic = true)

The random matrix MODULATED by distance rather than added to:

    W_ij = R_ij * exp(-r_ij / lambda) / sqrt(<exp(-2r/lambda)>)

What decays with distance here is the **variance** of a connection, not its mean, which is
the natural reading of "nearby neurons are more strongly connected". Entries stay
independent and zero-mean, so there is no outlier eigenvalue at any lambda and no
saturation ceiling -- the whole lambda axis is usable, unlike the additive family's `c`,
which runs out at 0.05.

The spectrum is then a generalised circular law set by the variance profile
`S_ij = exp(-2 r_ij / lambda)` rather than the plain one, with `rho` expected to track
`sqrt(rho(S))`.

The DIAGONAL IS KEPT, unlike the additive kernels. There `exp(0) = 1` would be the largest
entry in the matrix; here it only means the self-connection is drawn at full variance like
any other Gaussian entry, and keeping it is what makes `lambda -> Inf` reduce exactly to
the unstructured base family.

Normalisation is analytic: dividing by `sqrt(mean(exp(-2r/lambda)))` makes the entries
unit-rms in expectation without touching the realised draw.
"""
function make_mult_spatial_sampler(base_sampler!, lambda::Real; side::Int,
                                   periodic::Bool = true)
    lambda > 0 || error("lambda must be > 0, got $lambda")
    D = distances_for(side; periodic = periodic)
    Nk = size(D, 1)
    M = exp.(.-D ./ float(lambda))
    M ./= sqrt(mean(abs2, M))                  # unit rms modulation

    function mult_spatial_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        N == Nk || error("mult_spatial was built for N = $Nk but the network has N = $N; " *
                         "the sheet's side^2 must equal N")
        base_sampler!(W, N, sqrt(float(N)))    # unit rms, in place (see the sum sampler)
        scale = g / sqrt(N)
        @inbounds @simd for i in eachindex(W)
            W[i] = scale * W[i] * M[i]
        end
        return W
    end
    return mult_spatial_sampler!
end

# ===== Naming the families, so the two studies dispatch the same way =====
#
# The landmark sweep (studies/weight_families/) and the recording sweep
# (studies/q1_dimensionality/v2_autonomous/) must build byte-identical networks from the same
# seed, or the recordings are of networks whose landmarks were never measured. The only way to
# guarantee that is one definition of what each name means, here, used by both.

const FAMILY_NAMES = ["levy", "gauss", "lognormal", "gauss_plus_spatial",
                      "lognormal_plus_spatial", "dog_spatial", "sparse_dale",
                      "mult_spatial"]

# TWO PREDICATES, NOT ONE. `is_spatial_family` used to be `endswith(name, "_plus_spatial")`
# and gated two unrelated things: the side^2 == N geometry requirement, and "the shape
# parameter is a mixing weight in [0,1]". The three families added 2026-12-08 need the
# first and only one of them needs the second -- sparse_dale and mult_spatial are swept
# over lambda, which is emphatically not in [0,1]. A suffix test cannot express that.
const _SHEET_FAMILIES = ("gauss_plus_spatial", "lognormal_plus_spatial",
                         "dog_spatial", "sparse_dale", "mult_spatial")
const _MIXING_FAMILIES = ("gauss_plus_spatial", "lognormal_plus_spatial", "dog_spatial")

"Families laid out on a `side x side` sheet, so they require `side^2 == N`."
needs_sheet(family::AbstractString) = String(family) in _SHEET_FAMILIES

"Families whose swept parameter is the mixing weight `c`, which must lie in [0,1]."
is_mixing_family(family::AbstractString) = String(family) in _MIXING_FAMILIES

"Deprecated alias of [`needs_sheet`](@ref), kept so existing call sites read unchanged."
is_spatial_family(family::AbstractString) = needs_sheet(family)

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
# The key carries the kernel KIND and both lambdas. It used to be (side, lambda) alone,
# which was correct while one kernel shape existed and silently wrong the moment a second
# appeared: a DoG at the same (side, lambda1) would have been handed the exponential
# kernel, with nothing to notice.
const _KERNEL_CACHE = Dict{Tuple{Symbol,Int,Float64,Float64},Matrix{Float64}}()
const _DIST_CACHE = Dict{Tuple{Int,Bool},Matrix{Float64}}()
const _KERNEL_LOCK = ReentrantLock()

kernel_for(side::Int, lambda::Real) =
    lock(_KERNEL_LOCK) do
        get!(() -> spatial_kernel(side, float(lambda)),
             _KERNEL_CACHE, (:exp, side, float(lambda), 0.0))
    end

"The DoG kernel for one (side, lambda1, lambda2), built once and shared."
dog_kernel_for(side::Int, lambda1::Real, lambda2::Real) =
    lock(_KERNEL_LOCK) do
        get!(() -> dog_kernel(side, float(lambda1), float(lambda2)),
             _KERNEL_CACHE, (:dog, side, float(lambda1), float(lambda2)))
    end

"The torus distance matrix for one sheet, built once and shared (73 MB at N = 3025)."
distances_for(side::Int; periodic::Bool = true) =
    lock(_KERNEL_LOCK) do
        get!(() -> torus_distances(side; periodic = periodic), _DIST_CACHE, (side, periodic))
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
                        side::Int = 55, lambda::Real = 1.0, sigma::Real = 1.0,
                        lambda2::Real = 3.0, degree::Real = 50.0, exc_frac::Real = 0.8)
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
    # param is the mixing weight c, as for the two sums above; the DoG's two widths are
    # held fixed, the way lambda is for them.
    f == "dog_spatial" &&
        return make_spatial_sum_sampler(make_gaussian_sampler(),
                                        dog_kernel_for(side, lambda, lambda2); c = param)
    # param is lambda for both of these -- the structure IS the family, so there is no
    # mixing weight to sweep.
    f == "sparse_dale" &&
        return make_sparse_dale_sampler(param; side = side, degree = degree,
                                        exc_frac = exc_frac)
    f == "mult_spatial" &&
        return make_mult_spatial_sampler(make_gaussian_sampler(), param; side = side)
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
                          side::Int = 55, lambda::Real = 1.0, sigma::Real = 1.0,
                          lambda2::Real = 3.0, degree::Real = 50.0, exc_frac::Real = 0.8)
    if needs_sheet(family) && side^2 != N
        error("family $family needs side^2 == N, but side=$side gives $(side^2) and N=$N")
    end
    f! = family_sampler(family, param; side = side, lambda = lambda, sigma = sigma,
                        lambda2 = lambda2, degree = degree, exc_frac = exc_frac)
    Random.seed!(seed)
    return RNN(N, 1.0, f!, tanh)
end
