# recorders.jl — Recorder factories for run_simulation!

using Statistics

"""
    combine_recorders(recorders...) -> Function

Combines multiple recorder functions into a single zero-allocation recorder.

Uses `foreach` over a tuple, allowing the Julia compiler to unroll the calls
and avoid dynamic dispatch overhead.

# Example
```julia
hist, sub_rec = create_subsampler(rnn.state, [1, 2], 500)
means, vars, mac_rec = create_macro_tracker(500)
combined_rec = combine_recorders(sub_rec, mac_rec)
run_simulation!(rnn, 600, Quenched(); warmup_T=100, recorder=combined_rec)
```

Alternatively, pass recorders as a tuple directly to `run_simulation!`:
```julia
run_simulation!(rnn, 600, Quenched(); warmup_T=100, recorder=(sub_rec, mac_rec))
```
"""
function combine_recorders(recorders...)
    function combined_recorder(state::AbstractVector, t::Int)
        foreach(rec -> rec(state, t), recorders)
    end
    return combined_recorder
end

"""
    create_subsampler(state_prototype::AbstractVector, tracked_indices::Vector{Int}, T::Int) -> (Matrix, Function)

Create a recorder that saves only specified indices of the RNN state at each step.

Returns a tuple `(history, recorder)` where:
- `history::AbstractMatrix`: Pre-allocated buffer of size `(length(tracked_indices), T)`.
  Inherits the device and element type from `state_prototype` for GPU compatibility.
  The `i`-th row records the `tracked_indices[i]`-th neuron's activity.
- `recorder::Function`: Zero-allocation recorder with signature `(state, t)` that saves
  `state[tracked_indices]` into column `t` of `history` via `@views`.

# Arguments
- `state_prototype::AbstractVector`: A reference state to determine array device and type.
- `tracked_indices::Vector{Int}`: Indices of neurons to record (1 ≤ indices ≤ N).
- `T::Int`: Total number of recording steps (should be `T_simulation - warmup_T`).

# Example
```julia
indices = [1, 5, 10]
hist, rec = create_subsampler(rnn.state, indices, 400)
run_simulation!(rnn, 500, Quenched(); warmup_T=100, recorder=rec)
# hist[:, t] now contains [state[1], state[5], state[10]] at recording step t
```
"""
function create_subsampler(state_prototype::AbstractVector, tracked_indices::Vector{Int}, T::Int)
    history = similar(state_prototype, length(tracked_indices), T)
    function recorder(state::AbstractVector, t::Int)
        @views history[:, t] .= state[tracked_indices]
    end
    return history, recorder
end

"""
    create_macro_tracker(T::Int) -> (Vector, Vector, Function)

Create a recorder that tracks mean and variance of the RNN state at each step.

Returns a tuple `(means, vars, recorder)` where:
- `means::Vector{Float64}`: Pre-allocated buffer of size `T`, recording `mean(state)` per step.
- `vars::Vector{Float64}`: Pre-allocated buffer of size `T`, recording `var(state)` per step.
- `recorder::Function`: Zero-allocation recorder with signature `(state, t)` that computes
  and records the mean and variance of `state` into columns `t`.

# Arguments
- `T::Int`: Total number of recording steps (should be `T_simulation - warmup_T`).

# Example
```julia
means, vars, rec = create_macro_tracker(400)
run_simulation!(rnn, 500, Quenched(); warmup_T=100, recorder=rec)
# means[t] and vars[t] now contain statistics at recording step t
```
"""
function create_macro_tracker(T::Int)
    means = zeros(Float64, T)
    vars = zeros(Float64, T)
    function recorder(state::AbstractVector, t::Int)
        means[t] = mean(state)
        vars[t] = var(state)
    end
    return means, vars, recorder
end

"""
    create_active_fraction_tracker(T::Int, epsilon::Float64=1e-4) -> (Vector, Function)

Create a recorder that tracks the fraction of "active" (non-small) neurons at each step.

A neuron is considered active if `|state[i]| > epsilon`. This recorder computes the
fraction of active neurons without allocating intermediate arrays.

Returns a tuple `(active_frac, recorder)` where:
- `active_frac::Vector{Float64}`: Pre-allocated buffer of size `T`, recording the fraction
  of active neurons per step.
- `recorder::Function`: Zero-allocation recorder with signature `(state, t)` that counts
  active neurons and records the fraction.

# Arguments
- `T::Int`: Total number of recording steps (should be `T_simulation - warmup_T`).
- `epsilon::Float64`: Threshold for considering a neuron active (default 1e-4).

# Example
```julia
active_frac, rec = create_active_fraction_tracker(400, 0.01)
run_simulation!(rnn, 500, Quenched(); warmup_T=100, recorder=rec)
# active_frac[t] now contains the fraction of neurons with |state[i]| > 0.01 at step t
```
"""
function create_active_fraction_tracker(T::Int, epsilon::Float64 = 1e-4)
    active_frac = zeros(Float64, T)
    function recorder(state::AbstractVector, t::Int)
        active_frac[t] = count(x -> abs(x) > epsilon, state) / length(state)
    end
    return active_frac, recorder
end

"""
    create_full_trajectory_recorder(state_prototype::AbstractVector, T::Int) -> (Matrix, Function)

Create a recorder that saves the entire state vector at every timestep.

Returns a tuple `(trajectory, recorder)` where:
- `trajectory::AbstractMatrix`: Pre-allocated buffer of size `(N, T)`.
  Inherits the device and element type from `state_prototype` for full GPU compatibility.
  Column `t` contains the full state vector at recording step `t`.
- `recorder::Function`: Recorder with signature `(state, t)` that copies
  `state` into column `t` of `trajectory` (zero-allocation).

# Arguments
- `state_prototype::AbstractVector`: A reference state to determine array device and type.
- `T::Int`: Number of recorded timesteps (total steps minus warmup).

# Example
```julia
traj, rec = create_full_trajectory_recorder(rnn.state, 300)
run_simulation!(rnn, 400, Quenched(); warmup_T=100, recorder=rec)
# traj[:, t] now contains the full state at recording step t
```
"""
function create_full_trajectory_recorder(state_prototype::AbstractVector, T::Int)
    trajectory = similar(state_prototype, length(state_prototype), T)
    function recorder(state::AbstractVector, t::Int)
        trajectory[:, t] .= state
    end
    return trajectory, recorder
end

"""
    create_strided_trajectory_recorder(state_prototype::AbstractVector, T::Int, stride::Int) -> (Matrix, Function)

Creates a trajectory recorder that only saves the network state every `stride` timesteps.
The returned matrix has dimensions `(N, floor(T / stride))`.

# Arguments
- `state_prototype::AbstractVector`: A reference state to determine array device and type.
- `T::Int`: Total number of recording steps (should be `T_simulation - warmup_T`).
- `stride::Int`: Number of steps between recorded snapshots (must be >= 1).

# Example
```julia
traj, rec = create_strided_trajectory_recorder(rnn.state, 1000, 10)
run_simulation!(rnn, 1000, Quenched(); recorder=rec)
# traj[:, k] contains the state at t = k * stride (k = 1, 2, ..., 100)
```
"""
function create_strided_trajectory_recorder(state_prototype::AbstractVector, T::Int, stride::Int)
    if stride < 1
        error("Stride must be >= 1")
    end
    n_steps = div(T, stride)
    trajectory = similar(state_prototype, length(state_prototype), n_steps)
    function recorder(state::AbstractVector, t::Int)
        if t % stride == 0
            idx = div(t, stride)
            trajectory[:, idx] .= state
        end
    end
    return trajectory, recorder
end
