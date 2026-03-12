# pruning.jl — Weight pruning utilities (Paper 2, Appendix K)

"""
    prune!(W::Matrix, frac::Float64, side::Symbol) -> nothing

Zero out a fraction of the entries of W by magnitude, from a specified end.

# Arguments
- `W::Matrix`: Weight matrix to prune (modified in-place).
- `frac::Float64`: Fraction of weights to zero (by magnitude). Should be in (0, 1).
- `side::Symbol`: Which end to prune from.
  - `:bottom`: Zero the smallest-magnitude `frac` fraction (keep top weights).
  - `:top`:    Zero the largest-magnitude `frac` fraction (keep bottom weights).

# Example
```julia
prune!(W, 0.95, :bottom)  # Zero out bottom 95% of weights (smallest magnitudes)
prune!(W, 0.05, :top)     # Zero out top 5% of weights (largest magnitudes)
```
"""
function prune!(W::AbstractMatrix, frac::Float64, side::Symbol)
    if side ∉ (:top, :bottom)
        error("side must be :top or :bottom, got :$side")
    end
    if !(0 < frac < 1)
        error("frac must be in (0, 1), got $frac")
    end

    abs_W = abs.(vec(W))
    n = length(abs_W)

    if side == :bottom
        # Find the frac-th percentile; zero everything at or below it
        threshold = partialsort(abs_W, Int(ceil(n * frac)))
        W[abs.(W) .<= threshold] .= 0.0
    else  # :top
        # Find the (1-frac)-th percentile; zero everything at or above it
        threshold = partialsort(abs_W, Int(floor(n * (1 - frac))) + 1)
        W[abs.(W) .>= threshold] .= 0.0
    end
end

"""
    with_pruned_weights(rnn::RNN, frac::Float64; mode::Symbol=:bottom) -> RNN

Return a new RNN with a pruned copy of the weight matrix W.

Does not modify the original RNN. Creates a new RNN with identical parameters but a pruned
copy of W.

# Arguments
- `rnn::RNN`: The source RNN.
- `frac::Float64`: Pruning fraction (fraction to zero out).
- `mode::Symbol`: Pruning mode (default :bottom).
  - `:bottom`: Zero the bottom `frac` fraction (smallest magnitudes).
  - `:top`:    Zero the top `frac` fraction (largest magnitudes).

# Returns
A new RNN with pruned W, all other fields copied.

# Example
```julia
rnn_pruned = with_pruned_weights(rnn, 0.95; mode=:bottom)  # Zero bottom 95%
```
"""
function with_pruned_weights(rnn::RNN, frac::Float64; mode::Symbol = :bottom)
    if mode ∉ (:top, :bottom)
        error("mode must be :top or :bottom, got :$mode")
    end

    # Copy the RNN
    rnn_new = deepcopy(rnn)

    # Apply pruning to the copied weight matrix
    prune!(rnn_new.W, frac, mode)

    return rnn_new
end
