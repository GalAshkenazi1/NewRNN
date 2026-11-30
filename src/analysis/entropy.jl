using Statistics
using Random


## MPE code

"""
    Delay embedding: row(t) = (x[t], x[t+tau], ..., x[t+(m-1)*tau])
"""
function embed(x::AbstractVector, m::Int, tau::Int=1)
    n = length(x) - (m-1) * tau
    return reduce(hcat, [x[k * tau + 1 : k * tau + n] for k in 0:(m-1)])
end

"""
    All m! permutations of 1:m, in lexicographic order.

    Replaces Combinatorics.permutations, which was the file's only use of that package.
"""
function _permutations(m::Int)
    m == 1 && return [[1]]
    out = Vector{Vector{Int}}()
    for p in _permutations(m - 1), i in 1:m
        q = copy(p)
        insert!(q, i, m)        # drop m into every slot of each shorter permutation
        push!(out, q)
    end
    return sort!(out)           # lexicographic, so the slot numbering is stable across runs
end

# Built once per m, not once per call. Rebuilding the table inside pattern_probs was the dominant
# cost, because rcmpe_s calls pattern_probs once per offset -- s times at scale s.
const _PATTERN_INDEX = Dict{Int, Dict{Vector{Int}, Int}}()

"""
    Pattern table: maps each of the m! orderings to its slot in the count vector.
"""
function pattern_index(m::Int)
    return get!(_PATTERN_INDEX, m) do
        Dict(p => i for (i, p) in enumerate(_permutations(m)))
    end
end
"""
    Probabilities of the m! patterns.
"""
function pattern_probs(x::AbstractVector, m::Int, tau::Int=1)
    E = embed(x, m, tau)
    n = size(E, 1)
    index = pattern_index(m)
    counts = zeros(Int, factorial(m))

    for t in 1:n
        # No `.- 1` here: the table is keyed by permutations of 1:m, so sortperm's own output is
        # already the key. Subtracting 1 produced 0-based vectors that matched nothing.
        # The stable sort makes ties break by time order, which matters because saturated tanh
        # values can be bit-identical in Float64 -- without it the pattern would be arbitrary.
        pat = sortperm(E[t, :]; alg=Base.Sort.DEFAULT_STABLE)
        counts[index[pat]] += 1
    end

    return counts ./ n
end

"""
    Normalized Shannon entropy
"""
function entropy_from_probs(p::AbstractVector, m::Int)
    p = p[p .> 0]
    return -sum(p .* log.(p)) / log(factorial(m))
end

"""
    Regular Permutation Entropy
"""
function permutation_entropy(x::AbstractVector, m::Int=3, tau::Int=1)
    return entropy_from_probs(pattern_probs(x, m, tau), m)
end

""" 
    Crate non-overlapping means of length s
"""
function coarse_grain(x::AbstractVector, s::Int, offset::Int=0)
    x = x[offset + 1:end]
    n = div(length(x), s) * s
    M = reshape(x[1:n], s, :)
    return vec(mean(M; dims=1))
end

"""
    Plain MPE at scale 's'.
"""
function mpe_s(x::AbstractVector, s::Int, m::Int=3, tau::Int=1)
    return permutation_entropy(coarse_grain(x, s, 0), m, tau)
end

"""
    Refined Composite MPE (rcMPE).
    Averages pattern prbs over all s offsets, then takes entropy.
"""
function rcmpe_s(x::AbstractVector, s::Int, m::Int=3, tau::Int=1)
    p = sum(pattern_probs(coarse_grain(x, s, k), m, tau) for k in 0:(s-1)) ./ s
    return entropy_from_probs(p, m)
end

"""
    X is (N, T) matrix. Outputs matrix where each row is one MPE curve.
"""
function multiscale_pe_matrix(X::AbstractMatrix, scales::AbstractVector{<:Integer}; 
                                m::Int=3, tau::Int=1, method=rcmpe_s)
    N, T = size(X)
    out = fill(NaN, N, length(scales))

    for i in 1:N
        for (j, s) in enumerate(scales)
            if div(T, s) <= (m-1) * tau
                continue # too short for this scale, put NaN
            end
            out[i, j] = method(X[i, :], s, m, tau)
        end
    end
    return out
end

## RQA ENTR code

"""
    Center each row and scale it to unit variance.
"""
function zscore_rows(X::AbstractMatrix; tol::Real=1e-8)
    mu = mean(X; dims=2)
    sd = std(X; dims=2)
    # A row with no variance -- a neuron parked at the fixed point -- would divide by zero. The
    # floor makes its centered row contribute exactly 0 to every pairwise distance, rather than a
    # NaN that would spread through the whole recurrence matrix.
    return (X .- mu) ./ max.(sd, tol)
end

"""
    Delay embedding of NxT multichannel series.
"""
function embed_multichannel(X::AbstractMatrix, m::Int, tau::Int=1)
    N, T = size(X)
    n = T -(m - 1) * tau
    E = Matrix{Float64}(undef, n, N * m)

    for i in 1:N, k in 0:(m-1)
        E[:, (i-1) * m + k + 1] = X[i, k* tau + 1 : k * tau + n]
    end

    return E
end

"""
    Choose epsilon based on fraction of pairs
"""
function choose_eps(E::AbstractMatrix, rr::Real, n_pairs::Int=1_000_000,
                    rng::AbstractRNG=Random.default_rng())
    n = size(E, 1)
    n < 2 && throw(ArgumentError("need at least 2 embedded states, got $n"))
    d = Vector{Float64}(undef, n_pairs)
    for q in 1:n_pairs
        i = rand(rng, 1:n)
        j = mod1(i + rand(rng, 1:(n-1)), n)   # offset in 1:(n-1) guarantees j != i
        s = 0.0
        for k in axes(E, 2)
            s += (E[i, k] - E[j, k])^2
        end
        d[q] = sqrt(s)
    end
    return quantile(d, rr) # TODO: add std option
end

"""
    Build recurrence matrix: R[i,j] = T iff states i,j are within epsilon
"""
function recurrence_matrix(E::AbstractMatrix, eps::Real)
    n = size(E, 1)
    R = falses(n, n)
    e2 = eps^2
    for j in 1:n
        R[j, j] = true
        for i in j+1:n
            s = 0.0
            for k in axes(E, 2)
                s += (E[i, k] - E[j, k])^2
            end
            R[i, j] = R[j, i] = (s <= e2)
        end
    end
    return R
end

"""
    Lengths of the maximal runs of `true` in a boolean sequence.
"""
function run_lengths(v)
    lens = Int[]
    c = 0
    for b in v
        if b
            c += 1
        elseif c > 0
            push!(lens, c)
            c = 0
        end
    end
    c > 0 && push!(lens, c)     # a run still open at the end is a run
    return lens
end

function rqa_entr(R::AbstractMatrix{Bool}; lmin::Int=2)
    n = size(R, 1)

    # Diagonal line lengths above the main diagonal. R is symmetric, so the upper triangle carries
    # the same length distribution as the full plot, and starting at k=1 drops the line of
    # identity (k=0), which is trivially one unbroken line of length n.
    lens = Int[]
    for k in 1:(n-1)
        append!(lens, run_lengths(R[i, i+k] for i in 1:(n-k)))
    end

    filter!(l -> l >= lmin, lens)
    isempty(lens) && return NaN

    p = [count(==(l), lens) for l in unique(lens)] ./ length(lens)
    return -sum(p .* log.(p))
end


# =====================================================================================
# The metric-layer wrappers.
#
# Everything above is a primitive that works on one vector. These are the entry points a
# sweep or the metrics runner calls: they take the N x T matrix, handle the cases that
# are not errors but are not answers either, and return NamedTuples in the same shape as
# participation.jl and svca.jl -- a value plus the flags that say whether to trust it.
#
# The contract they implement is the one written in test/runtests.jl's entropy testset:
# collapse flags, n_dropped / n_active, per-scale scale_ok, and a driver that must agree
# exactly with the standalone entry points.
# =====================================================================================

export compute_multiscale_permutation_entropy, compute_pe_diversity,
       compute_rqa_entropy, rqa_epsilon, compute_entropy_metrics

"Default MPE scales. 10 is where T = 4000 still clears the windows-per-pattern floor."
const DEFAULT_PE_SCALES = 1:10

"""
Windows needed per scale before a permutation entropy is reported: 50 per pattern.

PE is a histogram over m! cells, so its bias goes as (m!-1)/(2 n). Below this floor the
estimate is dominated by that bias rather than by the dynamics, and reporting it as a
number -- next to numbers from scales that cleared the floor -- would invite a comparison
that is not there. Under-sampled scales come back NaN with `scale_ok = false`; scales that
are outright impossible (no windows at all) throw instead, because that is a caller error.
"""
_pe_window_floor(m::Int) = 50 * factorial(m)

# --- pattern encoding ---------------------------------------------------------------
# A Lehmer-code rank rather than the Dict lookup in pattern_probs: the metrics runner
# calls this once per window per neuron per scale, which at N = 2000 is tens of millions
# of windows, and a Dict lookup plus a fresh sortperm vector per window dominates.

"Rank of the ordinal pattern of `w[1:m]` in lexicographic order, in 1:m!. Ties break by time order."
@inline function _pattern_rank(w::AbstractVector{Float64}, m::Int)
    r = 0
    @inbounds for i in 1:m
        c = 0
        for j in (i + 1):m
            # Strictly <, so an exact tie leaves the earlier index ranked first -- the same
            # rule the stable sortperm above gives, and it matters: saturated tanh values
            # are bit-identical often enough that an arbitrary tie rule would show up as
            # structure.
            (w[j] < w[i]) && (c += 1)
        end
        r += c * factorial(m - i)
    end
    return r + 1
end

"True if `w[1:m]` contains an exact tie."
@inline function _has_tie(w::AbstractVector{Float64}, m::Int)
    @inbounds for i in 1:m, j in (i + 1):m
        w[i] == w[j] && return true
    end
    return false
end

"Pattern counts of one series, plus the window and tie counts. Allocation-free in the loop."
function _pattern_counts!(counts::Vector{Int}, x::AbstractVector{Float64},
                          m::Int, tau::Int, buf::Vector{Float64})
    fill!(counts, 0)
    n = length(x) - (m - 1) * tau
    ntied = 0
    @inbounds for t in 1:n
        for k in 1:m
            buf[k] = x[t + (k - 1) * tau]
        end
        counts[_pattern_rank(buf, m)] += 1
        _has_tie(buf, m) && (ntied += 1)
    end
    return (n = n, n_tied = ntied)
end

_norm_entropy(counts::Vector{Int}, n::Int, m::Int) = begin
    h = 0.0
    @inbounds for c in counts
        c > 0 && (p = c / n; h -= p * log(p))
    end
    h / log(factorial(m))
end

"""
    compute_multiscale_permutation_entropy(X; scales=DEFAULT_PE_SCALES, m=3, tau=1)
        -> (mpe, mpe_mf, n_windows, n_tied_windows, scales, scale_ok, collapsed)

Permutation entropy across temporal scales, averaged over neurons.

`mpe[k]` is plain MPE at `scales[k]` (coarse-grain at offset 0); `mpe_mf[k]` is the
refined-composite form, which averages the pattern distribution over all `s` offsets
before taking the entropy and so wastes none of the series. Both are normalised to [0,1]
by log(m!), so 1 is "every ordinal pattern equally likely".

`n_windows` and `n_tied_windows` are summed over neurons. The tie count is worth reading:
it is the fraction of the estimate that rests on the tie-breaking rule rather than on
strict inequalities, and it rises sharply once units saturate against tanh.

This is the only metric here that works on a SINGLE neuron, which is what makes it the
most portable to a recording where you have few units.
"""
function compute_multiscale_permutation_entropy(X::AbstractMatrix;
        scales = DEFAULT_PE_SCALES, m::Int = 3, tau::Int = 1)
    m >= 2 || throw(ArgumentError("m must be at least 2, got $m"))
    tau >= 1 || throw(ArgumentError("tau must be at least 1, got $tau"))
    sc = collect(Int, scales)
    all(>(0), sc) || throw(ArgumentError("scales must be positive, got $sc"))

    N, T = size(X)
    K = length(sc)
    mpe   = fill(NaN, K)
    mpemf = fill(NaN, K)
    nwin  = zeros(Int, K)
    ntie  = zeros(Int, K)
    ok    = falses(K)
    floor_ = _pe_window_floor(m)

    for (k, s) in enumerate(sc)
        n_cg = div(T, s)
        w = n_cg - (m - 1) * tau
        w >= 1 || throw(ArgumentError(
            "scale $s leaves $w windows of length $m in T = $T: nothing to estimate from"))
        ok[k] = w >= floor_
    end
    N == 0 && return (mpe = mpe, mpe_mf = mpemf, n_windows = nwin,
                      n_tied_windows = ntie, scales = sc, scale_ok = ok, collapsed = true)

    counts = zeros(Int, factorial(m))
    acc    = zeros(Float64, factorial(m))
    buf    = zeros(Float64, m)
    row    = Vector{Float64}(undef, T)

    for (k, s) in enumerate(sc)
        ok[k] || continue
        sum_mpe = 0.0; sum_mf = 0.0
        for i in 1:N
            @inbounds for t in 1:T
                row[t] = X[i, t]
            end
            cg = coarse_grain(row, s, 0)
            r = _pattern_counts!(counts, cg, m, tau, buf)
            sum_mpe += _norm_entropy(counts, r.n, m)
            nwin[k] += r.n
            ntie[k] += r.n_tied
            # Refined composite: average the DISTRIBUTION over offsets, then take entropy
            # once. Averaging the entropies instead is a different (and lower) quantity.
            fill!(acc, 0.0)
            for off in 0:(s - 1)
                cgo = coarse_grain(row, s, off)
                ro = _pattern_counts!(counts, cgo, m, tau, buf)
                @inbounds for q in eachindex(acc)
                    acc[q] += counts[q] / ro.n
                end
            end
            h = 0.0
            @inbounds for a in acc
                a > 0 && (p = a / s; h -= p * log(p))
            end
            sum_mf += h / log(factorial(m))
        end
        mpe[k]   = sum_mpe / N
        mpemf[k] = sum_mf / N
    end
    return (mpe = mpe, mpe_mf = mpemf, n_windows = nwin, n_tied_windows = ntie,
            scales = sc, scale_ok = ok, collapsed = false)
end

# --- the spread of PE across neurons -------------------------------------------------

"""
    _c4(n) -> Float64

The unbiasing factor for a sample standard deviation of `n` Gaussian samples:
c4 = sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2). NaN for n < 2.

Computed in log space from the half-integer recurrence rather than through a gamma
function, so this file needs no extra dependency.
"""
const _LGAMMA_HALF = Dict{Int,Float64}()
function _lgamma_half(k::Int)          # log Gamma(k/2)
    return get!(_LGAMMA_HALF, k) do
        acc = isodd(k) ? 0.5 * log(pi) : 0.0
        z   = isodd(k) ? 0.5 : 1.0
        while z + 1 <= k / 2 + 1e-12
            acc += log(z); z += 1
        end
        acc
    end
end
_c4(n::Integer) = n < 2 ? NaN : sqrt(2 / (n - 1)) * exp(_lgamma_half(n) - _lgamma_half(n - 1))

"""
    compute_pe_diversity(X; scales=DEFAULT_PE_SCALES, m=3, tau=1)
        -> (pe_sd, pe_sd_c4, mean_pe, collapsed)

The SPREAD of permutation entropy across neurons, per scale.

This is a different statistic from the mean, and the reason to compute it is specific:
in a heavy-tailed network a few units with outsized incoming weights drive hard while the
rest stay quiet, so the across-neuron spread should widen as the tail gets heavier --
giving a tail readout that needs neither all N neurons nor the tangent dynamics.

`pe_sd` is the Bessel-corrected sample sd; `pe_sd_c4` divides by c4(M) to remove the
remaining downward bias. c4 assumes Gaussian samples, so on a strongly non-Gaussian PE
distribution it over-corrects -- both are returned rather than one being chosen here.

`collapsed` when fewer than two neurons: a spread across one neuron is not a small number,
it is not defined.
"""
function compute_pe_diversity(X::AbstractMatrix;
        scales = DEFAULT_PE_SCALES, m::Int = 3, tau::Int = 1)
    sc = collect(Int, scales)
    K  = length(sc)
    N, T = size(X)
    pe_sd = fill(NaN, K); pe_c4 = fill(NaN, K); pe_mu = fill(NaN, K)
    N < 2 && return (pe_sd = pe_sd, pe_sd_c4 = pe_c4, mean_pe = pe_mu, collapsed = true)

    counts = zeros(Int, factorial(m)); buf = zeros(Float64, m)
    row = Vector{Float64}(undef, T)
    floor_ = _pe_window_floor(m)
    per = Vector{Float64}(undef, N)

    for (k, s) in enumerate(sc)
        n_cg = div(T, s)
        w = n_cg - (m - 1) * tau
        (w >= 1 && w >= floor_) || continue
        for i in 1:N
            @inbounds for t in 1:T
                row[t] = X[i, t]
            end
            r = _pattern_counts!(counts, coarse_grain(row, s, 0), m, tau, buf)
            per[i] = _norm_entropy(counts, r.n, m)
        end
        pe_mu[k] = mean(per)
        pe_sd[k] = std(per)                 # Bessel-corrected
        pe_c4[k] = pe_sd[k] / _c4(N)
    end
    return (pe_sd = pe_sd, pe_sd_c4 = pe_c4, mean_pe = pe_mu, collapsed = false)
end

# --- recurrence quantification --------------------------------------------------------

"""
Squared pairwise distances between time points, PER DIMENSION.

Dividing by the number of embedding columns is what makes a recurrence threshold
comparable across M. Without it, adding neurons inflates every distance, so the same eps
describes a tighter neighbourhood at larger M and any M-dependence of the result is partly
an artefact of the normalisation. Under d^2/M, replicating a block of neurons leaves the
recurrence structure exactly unchanged -- which is what the test pins.

Formed via the Gram matrix (BLAS) rather than a double loop: n is in the thousands.
"""
function _sqdist_per_dim(E::AbstractMatrix{Float64})
    n, p = size(E)
    G  = E * transpose(E)
    sq = [G[i, i] for i in 1:n]
    D2 = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        D2[i, j] = max(0.0, (sq[i] + sq[j] - 2 * G[i, j]) / p)
    end
    return D2
end

"The embedded, z-scored, length-capped state sequence. Contiguous prefix: a random
subsample of time points would destroy the diagonal lines the whole method reads."
function _rqa_states(X::AbstractMatrix, m::Int, tau::Int, max_points::Int)
    T = size(X, 2)
    n_use = min(T, max_points)
    Z = zscore_rows(Float64.(@view X[:, 1:n_use]))
    return embed_multichannel(Z, m, tau)
end

"Off-diagonal squared distances outside the Theiler window, as a flat vector."
function _offdiag(D2::AbstractMatrix{Float64}, theiler::Int)
    n = size(D2, 1)
    out = Float64[]
    sizehint!(out, div(n * (n - 1), 2))
    @inbounds for k in (theiler + 1):(n - 1), i in 1:(n - k)
        push!(out, D2[i, i + k])
    end
    return out
end

"""
    rqa_epsilon(X; rr_target=0.05, m=1, tau=1, max_points=2000, theiler=0) -> Float64

The recurrence threshold that puts `rr_target` of off-diagonal pairs inside it.

Computed from ALL off-diagonal pairs, not a random sample, so it is deterministic: two
calls on the same data give the same threshold, and a result is reproducible without
carrying an RNG seed alongside it.
"""
function rqa_epsilon(X::AbstractMatrix; rr_target::Real = 0.05, m::Int = 1, tau::Int = 1,
                     max_points::Int = 2000, theiler::Int = 0)
    0 < rr_target < 1 || throw(ArgumentError(
        "rr_target must be in (0,1), got $rr_target"))
    E = _rqa_states(X, m, tau, max_points)
    size(E, 1) >= 2 || throw(ArgumentError("need at least 2 states, got $(size(E,1))"))
    d = _offdiag(_sqdist_per_dim(E), theiler)
    isempty(d) && throw(ArgumentError("Theiler window $theiler leaves no pairs"))
    return sqrt(quantile(d, rr_target))
end

"""
    compute_rqa_entropy(X; rr_target=0.05, eps=nothing, m=1, tau=1,
                        max_points=2000, theiler=0, lmin=2)
        -> (entr, rr, det, l_max, n_lines)

Recurrence quantification of the population trajectory.

`entr` is the Shannon entropy of the DIAGONAL LINE LENGTH distribution (lengths >= lmin),
not of the recurrence points: it reads how varied the durations of repeated trajectory
segments are. For white noise it has a closed form, -ln(1-q) - q ln(q)/(1-q), which is
what the test checks -- an implementation that took the entropy of the point distribution
instead would still order the regimes correctly and still be wrong.

`entr` alone does not separate regimes: a periodic signal gives a HIGH entr, because its
diagonals sit at offsets P, 2P, ... with lengths T-kP that are all different. `det` and
`l_max` are the discriminators, and all five numbers come back together for that reason.

Pass `eps` to pin the threshold (then the result is NOT scale-free); pass `rr_target` to
have it chosen per input (then it is).
"""
function compute_rqa_entropy(X::AbstractMatrix; rr_target::Real = 0.05,
                             eps::Union{Nothing,Real} = nothing, m::Int = 1, tau::Int = 1,
                             max_points::Int = 2000, theiler::Int = 0, lmin::Int = 2)
    eps === nothing && (0 < rr_target < 1 || throw(ArgumentError(
        "rr_target must be in (0,1), got $rr_target")))
    E = _rqa_states(X, m, tau, max_points)
    n = size(E, 1)
    n >= 2 || throw(ArgumentError("need at least 2 states, got $n"))
    D2 = _sqdist_per_dim(E)

    e2 = if eps === nothing
        d = _offdiag(D2, theiler)
        isempty(d) && throw(ArgumentError("Theiler window $theiler leaves no pairs"))
        quantile(d, rr_target)
    else
        float(eps)^2
    end

    lens = Int[]
    n_rec = 0; n_pairs = 0
    @inbounds for k in (theiler + 1):(n - 1)
        runlen = 0
        for i in 1:(n - k)
            hit = D2[i, i + k] <= e2
            n_pairs += 1
            if hit
                n_rec += 1
                runlen += 1
            elseif runlen > 0
                runlen >= lmin && push!(lens, runlen)
                runlen = 0
            end
        end
        runlen >= lmin && push!(lens, runlen)
    end

    rr = n_pairs == 0 ? NaN : n_rec / n_pairs
    isempty(lens) && return (entr = NaN, rr = rr, det = 0.0, l_max = 0, n_lines = 0)

    tot = length(lens)
    h = 0.0
    for l in unique(lens)
        p = count(==(l), lens) / tot
        h -= p * log(p)
    end
    return (entr = h, rr = rr, det = sum(lens) / n_rec,
            l_max = maximum(lens), n_lines = tot)
end

# --- the driver ----------------------------------------------------------------------

"""
    compute_entropy_metrics(X; scales=DEFAULT_PE_SCALES, m=3, tau=1,
                            rr_target=0.05, eps=nothing, max_points=2000, theiler=0,
                            var_tol=1e-8)
        -> (mpe, mpe_mf, pe_sd_c4, rqa_entr, scales, scale_ok, collapsed,
            n_dropped, n_active)

Every entropy metric in one pass, with the shared pre-steps done once.

The pre-step that matters is dropping silent neurons. A unit parked at the fixed point has
no ordinal pattern at all -- its windows are all ties -- and it would otherwise pull the
mean PE down in proportion to how many units died, which reads as "the dynamics got
simpler" when what happened is that part of the network stopped existing. Dropped units are
counted, not hidden, and when none are left the result is `collapsed` with NaN throughout
rather than a number computed from nothing.

Agrees exactly with the standalone entry points on the same input: this is a convenience,
not a second implementation.
"""
function compute_entropy_metrics(X::AbstractMatrix; scales = DEFAULT_PE_SCALES,
        m::Int = 3, tau::Int = 1, rr_target::Real = 0.05,
        eps::Union{Nothing,Real} = nothing, max_points::Int = 2000,
        theiler::Int = 0, var_tol::Real = 1e-8)
    sc = collect(Int, scales)
    N  = size(X, 1)
    keep = [var(@view X[i, :]) >= var_tol for i in 1:N]
    n_active = count(keep)
    n_dropped = N - n_active

    if n_active == 0
        K = length(sc)
        return (mpe = fill(NaN, K), mpe_mf = fill(NaN, K), pe_sd_c4 = fill(NaN, K),
                rqa_entr = NaN, scales = sc, scale_ok = falses(K), collapsed = true,
                n_dropped = n_dropped, n_active = 0)
    end

    Xa = n_dropped == 0 ? X : @view X[findall(keep), :]
    pe  = compute_multiscale_permutation_entropy(Xa; scales = sc, m = m, tau = tau)
    div = compute_pe_diversity(Xa; scales = sc, m = m, tau = tau)
    rq  = compute_rqa_entropy(Xa; rr_target = rr_target, eps = eps,
                              max_points = max_points, theiler = theiler)

    return (mpe = pe.mpe, mpe_mf = pe.mpe_mf, pe_sd_c4 = div.pe_sd_c4,
            rqa_entr = rq.entr, scales = pe.scales, scale_ok = pe.scale_ok,
            collapsed = false, n_dropped = n_dropped, n_active = n_active)
end
