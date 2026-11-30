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

