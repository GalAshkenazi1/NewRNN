# HeavyRNN.jl Tutorial

A quick tour of the capabilities for studying chaos in recurrent neural networks with heavy-tailed weight distributions.

## Setup

```julia
using HeavyRNN
using Random
Random.seed!(42)
```

---

## 1. Creating an RNN

### Gaussian weights (Paper 2 baseline)

```julia
N = 100              # network size
g = 1.0              # gain parameter
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
```

### Symmetric α-stable weights (heavy-tailed)

```julia
alpha = 1.5          # α ∈ (0, 2]; α=2 is Gaussian
sampler = make_symmetric_stable_sampler(alpha)
rnn = RNN(N, 1.5, sampler, tanh)  # typically use higher gain for heavy tails
```

### Critical gain (transition to chaos)

```julia
N = 1000
alpha = 1.5
g_crit = predict_critical_gain(N, alpha)
println("Critical gain for α=$alpha, N=$N: $g_crit")

# Create RNN at the edge of chaos
rnn = RNN(N, g_crit, make_symmetric_stable_sampler(alpha), tanh)
```

---

## 2. Running Simulations

### Quenched dynamics (frozen weights)

Weights stay fixed across all timesteps.

```julia
T = 200
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
# trajectory is N × T matrix of states

println("Trajectory shape: $(size(trajectory))")
println("Final state norm: $(norm(trajectory[:, end]))")
```

### Annealed dynamics (resampled weights per step)

Weights resample from the distribution at each timestep. **Zero-allocation hot loop.**

```julia
reset_state!(rnn)
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Annealed(); recorder=rec)
```

### With warmup

Discard the first `warmup_T` steps (transient dynamics).

```julia
reset_state!(rnn)
T = 200
warmup_T = 50
trajectory, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)
# trajectory is N × (T - warmup_T) matrix
```

### With external input

Provide a time-dependent input signal.

```julia
reset_state!(rnn)
inputs = randn(N, T)  # N-dimensional input at each timestep
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); inputs=inputs, recorder=rec)
```

---

## 3. Lyapunov Analysis

### Maximal Lyapunov Exponent (MLE)

Measures growth rate of perturbations. Positive → chaos, negative → stable.

```julia
T = 300
warmup_T = 100
reset_state!(rnn)
mle = compute_mle(rnn, T, warmup_T, Quenched())

println("MLE: $mle")
if mle > 0
    println("  → Chaotic regime")
else
    println("  → Stable regime")
end
```

### Full Lyapunov spectrum

Compute multiple exponents (requires more computation).

```julia
reset_state!(rnn)
k = 10  # number of exponents to extract
spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, Quenched(); k=k)

println("Top $k Lyapunov exponents:")
for (i, λ) in enumerate(spectrum)
    println("  λ_$i = $(round(λ; digits=4))")
end
```

### Explore the chaos transition

```julia
gains = 0.7:0.1:1.5
mles = []

for g in gains
    reset_state!(rnn)
    rnn.g = g
    # Need to resample weights at new gain
    rnn.weight_sampler!(rnn.W, rnn.N, rnn.g)

    mle = compute_mle(rnn, T, warmup_T, Quenched())
    push!(mles, mle)
    println("g=$g → MLE=$(round(mle; digits=4))")
end
```

---

## 4. Network Dimensionality

### Participation Ratio (PR)

Measures effective dimensionality. PR=1 → all activity in one mode, PR=N → fully dimensional.

`compute_participation_ratio` is a pure function: record the trajectory first, then pass it in.

```julia
reset_state!(rnn)
T = 500
warmup_T = 100
trajectory, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)

res = compute_participation_ratio(trajectory)   # NamedTuple (pr, collapsed, n_dropped)
println("Participation ratio: $(round(res.pr; digits=2)) / $N")

# Normalized version ∈ [0, 1] — divide by the number of recorded neurons (PR/M)
pr_norm = res.pr / size(trajectory, 1)
println("Normalized PR: $(round(pr_norm; digits=3))")

# res.collapsed flags a dead (fixed-point) run, for which res.pr is NaN.
```

### Kaplan-Yorke Dimension

Fractal dimension of the attractor.

```julia
reset_state!(rnn)
spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, Quenched(); k=N)
d_ky = compute_lyapunov_dimension(spectrum)

println("Kaplan-Yorke dimension: $(round(d_ky; digits=2))")
```

---

## 5. Weight Pruning

Study network function by pruning weights.

### Keep only top 5% by magnitude

```julia
rnn_pruned = with_pruned_weights(rnn, 0.05; mode=:top)

reset_state!(rnn_pruned)
mle_pruned = compute_mle(rnn_pruned, T, warmup_T, Quenched())

println("Original MLE: $mle")
println("Pruned (top 5%) MLE: $mle_pruned")
println("Difference: $(mle - mle_pruned)")
```

### Zero bottom 80%

```julia
rnn_sparse = with_pruned_weights(rnn, 0.80; mode=:bottom)
reset_state!(rnn_sparse)
mle_sparse = compute_mle(rnn_sparse, T, warmup_T, Quenched())
```

---

## 6. Different Dynamics

### Paper 2: Discrete Post-activation (default)

`x_{t+1} = φ(W·x_t + input)`

```julia
rnn = RNN(N, 1.0, make_gaussian_sampler(), tanh)
# or explicitly:
rnn = RNN(N, 1.0, make_gaussian_sampler(), make_discrete_post_activation(tanh))
```

### Paper 1: Leaky Pre-activation (continuous-time)

`h_{t+1} = h_t + dt(-h_t + W·φ(h_t) + input)`

```julia
dt = 0.1
dynamics_pre = make_leaky_pre_activation(tanh, dt)
rnn = RNN(N, 1.0, make_gaussian_sampler(), dynamics_pre)

reset_state!(rnn)
traj, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
mle_pre = compute_mle(rnn, T, warmup_T, Quenched())
```

### Leaky Post-activation (rate model)

`r_{t+1} = r_t + dt(φ(W·r_t + input) - r_t)`

```julia
dt = 0.1
dynamics_post = make_leaky_post_activation(tanh, dt)
rnn = RNN(N, 1.0, make_gaussian_sampler(), dynamics_post)

reset_state!(rnn)
traj, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
mle_post = compute_mle(rnn, T, warmup_T, Quenched())
```

### Linear dynamics (no activation)

`x_{t+1} = W·x_t + input`

```julia
rnn = RNN(N, 1.0, make_gaussian_sampler(), make_discrete_linear())

reset_state!(rnn)
traj, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
mle_lin = compute_mle(rnn, T, warmup_T, Quenched())
```

---

## 7. Complete Example: Phase Diagram

Compare MLE across gain and tail-heaviness.

```julia
using Statistics

# Parameters
N = 200
T = 300
warmup_T = 100
gains = 0.6:0.1:1.4
alphas = [1.0, 1.5, 2.0]  # 1.0=heavy, 2.0=Gaussian

results = Dict()

for alpha in alphas
    mles = []
    sampler = make_symmetric_stable_sampler(alpha)

    for g in gains
        rnn = RNN(N, g, sampler, tanh)
        reset_state!(rnn)
        mle = compute_mle(rnn, T, warmup_T, Quenched())
        push!(mles, mle)
    end

    results[alpha] = mles
end

# Print phase diagram
println("Gain \\ α | 1.0   | 1.5   | 2.0  ")
println("---------|-------|-------|------")
for (i, g) in enumerate(gains)
    print("$(round(g; digits=1))    | ")
    for alpha in alphas
        mle = results[alpha][i]
        print("$(round(mle; digits=2)) | ")
    end
    println()
end
```

---

## 8. Recorders for Monitoring

Track specific observables during simulation without interrupting the hot loop.

### Subsample specific neurons

```julia
# Record only neurons 1, 10, 20, 50
indices = [1, 10, 20, 50]
hist, rec = create_subsampler(rnn.state, indices, 300)

reset_state!(rnn)
run_simulation!(rnn, 400, Quenched(); warmup_T=100, recorder=rec)

# hist[1, :] contains neuron 1's activity, hist[2, :] contains neuron 10, etc.
println("Neuron 1 activity shape: $(size(hist[1, :]))")
```

### Track mean and variance

```julia
T_record = 300
means, vars, rec = create_macro_tracker(T_record)

reset_state!(rnn)
run_simulation!(rnn, T_record + 100, Quenched(); warmup_T=100, recorder=rec)

# Visualize dynamics statistics
println("Mean state over time: ", means[1:10])
println("Variance over time: ", vars[1:10])
```

### Track active neurons

Count neurons with `|state[i]| > epsilon` at each step.

```julia
T_record = 300
epsilon = 0.01
active_frac, rec = create_active_fraction_tracker(T_record, epsilon)

reset_state!(rnn)
run_simulation!(rnn, T_record + 100, Quenched(); warmup_T=100, recorder=rec)

println("Fraction of active neurons over time: ", active_frac[1:10])
```

---

## 9. Chaos Diagnostics

Two direct signatures of chaos that complement Lyapunov analysis.

### Critical Slowing Down (Temporal Autocorrelation)

Near the edge of chaos, fluctuations persist longer — the autocorrelation decays slowly.
Use this to detect the transition without computing a full Lyapunov spectrum.

```julia
N = 100
rnn = RNN(N, 1.0, make_gaussian_sampler(), tanh)
T = 500
warmup_T = 100

# Record trajectory, then compute autocorrelation of mean activity
trajectory, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)

autocorr = compute_autocorrelation(trajectory, 50)  # lags 0..50
println("Autocorrelation at lag 1:  $(round(autocorr[2]; digits=4))")
println("Autocorrelation at lag 10: $(round(autocorr[11]; digits=4))")
# Near edge of chaos: slow decay (high values at large lags)
# Deep in chaos: fast decay toward zero
```

### Direct Trajectory Divergence

Measure how quickly two nearby initial conditions separate. Exponential growth confirms chaos.

```julia
reset_state!(rnn)

# Returns ||x(t) - x'(t)||₂ for t = 1..T
distances = compute_trajectory_divergence(rnn, 200, Quenched(); epsilon=1e-8)

println("Initial distance:   $(distances[1])")
println("Distance at t=100:  $(distances[100])")
println("Distance at t=200:  $(distances[end])")
# In a chaotic network: distances grow roughly exponentially
# In a stable network: distances stay bounded or decay
```

### Combining diagnostics for the chaos transition

```julia
gains = [0.7, 0.9, 1.0, 1.1, 1.3]
T = 300
warmup_T = 100

for g in gains
    rnn_g = RNN(100, g, make_gaussian_sampler(), tanh)

    # MLE
    mle = compute_mle(rnn_g, T, warmup_T, Quenched())

    # Autocorrelation persistence (lag-10 value)
    traj, rec = create_full_trajectory_recorder(rnn_g.state, T - warmup_T)
    run_simulation!(rnn_g, T, Quenched(); warmup_T=warmup_T, recorder=rec)
    autocorr = compute_autocorrelation(traj, 10)
    ac10 = autocorr[11]

    # Divergence at t=100
    reset_state!(rnn_g)
    dists = compute_trajectory_divergence(rnn_g, 100, Quenched())

    println("g=$g | MLE=$(round(mle;digits=3)) | AC(10)=$(round(ac10;digits=3)) | div=$(round(dists[end];digits=4))")
end
```

---

## 10. Visualization

All five plotting functions wrap `Plots.jl`. Call them directly on analysis outputs.

### Network Activity Heatmap

```julia
rnn = RNN(100, 1.2, make_gaussian_sampler(), tanh)
T = 200
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); recorder=rec)

p = plot_network_activity(trajectory; neurons=50)
# display(p)  # in interactive sessions
```

### MLE vs Gain (Chaos Transition)

```julia
N = 100
gains = 0.6:0.1:1.5
rnn_base = RNN(N, 1.0, make_gaussian_sampler(), tanh)

mles = threaded_gain_sweep(rnn_base, collect(gains), 300, 100, Quenched())
g_crit = predict_critical_gain(N, 2.0)

p = plot_mle_transition(collect(gains), mles, g_crit)
# display(p)
```

### Lyapunov Spectrum

```julia
rnn = RNN(50, 1.3, make_gaussian_sampler(), tanh)
reset_state!(rnn)
spectrum = extract_lyapunov_spectrum(rnn, 300, 100, Quenched(); k=50)

p = plot_lyapunov_spectrum(spectrum)
# display(p)
```

### Critical Slowing Down

```julia
rnn = RNN(100, 1.0, make_gaussian_sampler(), tanh)
T = 500
trajectory, rec = create_full_trajectory_recorder(rnn.state, 400)
run_simulation!(rnn, 500, Quenched(); warmup_T=100, recorder=rec)
autocorr = compute_autocorrelation(trajectory, 60)

p_lin = plot_critical_slowing_down(autocorr)               # linear y-axis
p_log = plot_critical_slowing_down(autocorr; log_y=true)   # log y-axis
# display(p_log)
```

### Trajectory Divergence

```julia
rnn = RNN(100, 1.3, make_gaussian_sampler(), tanh)  # chaotic
reset_state!(rnn)
distances = compute_trajectory_divergence(rnn, 200, Quenched())

p = plot_trajectory_divergence(distances)
# display(p)  # shows exponential growth on log scale
```

---

## 11. Parallel Parameter Sweeps

Compute Lyapunov exponents across multiple gain values in parallel.

```julia
# Define a range of gains to test
gains = [0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5]

# Create base RNN
rnn_base = RNN(100, 1.0, make_gaussian_sampler(), tanh)

# Sweep in parallel (uses all available threads)
T = 300
warmup_T = 100
mles = threaded_gain_sweep(rnn_base, gains, T, warmup_T, Quenched())

# Plot results
for (g, mle) in zip(gains, mles)
    chaos_label = mle > 0 ? "chaotic" : "stable"
    println("g=$g → MLE=$(round(mle; digits=4)) ($chaos_label)")
end
```

Each thread gets an independent copy of `rnn_base`, so modifications are thread-safe.

---

## Key Parameters Reference

| Parameter | Range | Notes |
|-----------|-------|-------|
| `N` | 10–10000+ | Network size; larger → slower analysis |
| `g` (gain) | (0, ∞) | Controls weight scaling; g↑ → chaos |
| `g_crit` | ∼ 1/√2 (Gaussian) | Critical gain; g > g_crit → chaotic |
| `alpha` (Lévy) | (0, 2] | Heavy-tail parameter; α↓ → heavier tails |
| `T` (timesteps) | 100–1000+ | Duration; larger → better MLE estimate |
| `warmup_T` | 0–T/5 | Transient discard; larger → fewer artifacts |
| `k` (spectrum) | 1–N | Number of Lyapunov exponents; k↑ → slower |
| `dt` (pre-activation) | 0.01–0.5 | Euler step size; smaller → better accuracy |

---

## Performance Tips

1. **Zero-allocation hot loop**: Annealed stepping allocates ~0 bytes per step after JIT warmup.
2. **Large networks**: For N > 1000, prefer MLE (k=1) over full spectrum (k=N).
3. **Warmup matters**: Always use `warmup_T ≥ 50` for reliable exponents.
4. **Repeatability**: Set `Random.seed!()` before creating samplers.
5. **Pruning overhead**: `with_pruned_weights` does a `deepcopy`, so prefer in-place `prune!` for repeated experiments.

---

## Next Steps

- Reproduce Paper 2, Fig. 2: MLE vs. gain for α ∈ {1.0, 1.5, 2.0} using `threaded_gain_sweep` + `plot_mle_transition`
- Measure how pruning affects PR and D_KY
- Compare pre-activation vs. post-activation vs. leaky-post-activation chaos onset
- Use `compute_autocorrelation` to locate the edge of chaos without computing the full Lyapunov spectrum
- Use `compute_trajectory_divergence` to visualize sensitivity to initial conditions
- Study finite-size effects: how does `g_crit` scale with N?
- Combine `plot_critical_slowing_down` across multiple gain values to observe the transition signature
