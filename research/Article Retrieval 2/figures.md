This file describes the way to reproduce figures from the original paper: "Slow Transition to Low-Dimensional Chaos in
Heavy-Tailed Recurrent Neural Networks" Xie at el. 2025.


# RNN Conventions
All RNNs used here should have dynamics parallel to the ones in the paper:

$$x_i(t+1) = \phi\left(\sum_{j=1}^{N} W_{ij}x_j(t) + I_i(t)\right)$$

# Color convention
- Alpha values: 2.0 (pink), 1.5 (cyan), 1.0 (yellow), 0.5 (blue)
- Quenched vs Annealed: annealed (orange), quenched (blue)

# Figure 1A

## Description
Prediction of g* as function of N, for different alpha values. The g* values are calculated based on eq. 7a+b from the paper. The parallel function is `predict_critical_gain(N::Int, alpha::Float64; n_samples::Int=1000)`.
- X-axis: N (number of neurons)
- Y-axis: g* (predicted value)

## Parameters
- N: log values from 10^0 to 10^4
- alpha: [1.0, 1.5, 2.0]
- n_samples: to be decided.

# Figure 1B

## Description
The fraction of small (<=ε) final state components in linear networks evolved for T steps from random initial conditions as a function of g. 
The anneled case showns one simulation per g value.
In the quenched case there are multipile simulation for each g, each individual realization is a thin blue line. and the average over the realizations is in thick blue.

## Parameters
- N: 3000
- alpha: 1.0
- T: 100
- ε: 0.1
 
# Figure 1C

## Description
Same as 1B.

## Parameters
Same as 1B, except:
- N: 100 

# Figure 2
A, B and C have the same structure, but computed on diffrent N values.

## Description
A graph of the Maximum Lyapunov Exponent as function of the gain (g), computed over 3 different values of alpha. The predicted g* values are marked in vertical dashed lines (corresponding to alpha color.)

The curves in the graph show mean across 10 trials. The relevant `function: compute_mle(rnn::RNN, T::Int warmup_T::Int, wmode::Union{Quenched,Annealed};inputs=nothing, dt::Float64=0.1)`.

There should be no input, but the systems can't start on the 0-vector. (it'll stay there).

## Parameters
- N: (A) 1000, (B) 3000, (C) 10000
- alphas: [1.0, 1.5, 2.0]
- g: log-scaled from 10^-2 to 10^1
- T: 3000, number of steps
- K: 100, number of last steps to calculate MLE

# Figure 3A

## Description
Distributions of top 100 Lyapunov exponents for varying alphas. 
x-axis (exponents) truncated at the left to omit near-zero tails for clarity. Y-axis is the probability density.

The curves in the graph show mean across 10 trials.

# Figure 3B
