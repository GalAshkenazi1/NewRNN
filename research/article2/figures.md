This file describes the way to reproduce figures from the original paper: "Slow Transition to Low-Dimensional Chaos in
Heavy-Tailed Recurrent Neural Networks" Xie at el. 2025.


# RNN Conventions
All RNNs used here should have dynamics parallel to the ones in the paper:

$$x_i(t+1) = \phi\left(\sum_{j=1}^{N} W_{ij}x_j(t) + I_i(t)\right)$$

# Color convention
- Alpha values: 2.0 (pink), 1.5 (cyan), 1.0 (yellow), 0.5 (blue)
- Quenched vs Annealed: annealed (orange), quenched (blue)

# Saving conventions
All data should be saved in a `/research/article2/figures` as png images + raw data (input to the plot functions).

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

The curves in the graph show mean across 10 trials - Add shaded regions to denote +-1 standard deviation.

The relevant function is `function: compute_mle(rnn::RNN, T::Int warmup_T::Int, wmode::Union{Quenched,Annealed};inputs=nothing, dt::Float64=0.1)`.

There should be no input, but the systems can't start on the 0-vector. (it'll stay there).

## Parameters
- N: (A) 1000, (B) 3000, (C) 10000
- alphas: [1.0, 1.5, 2.0]
- g: log-scaled from 10^-2 to 10^1
- T: 3000, number of steps
- K: 100, number of last steps to calculate MLE


# Figure 3A

## Description
Probability density of top 100 Lyapunov exponents for varying alphas. 
x-axis (exponents) truncated at the left (-0.40) to omit near-zero tails for clarity. Y-axis is the probability density.
All calculated at g* - predicted value for N, alpha (`predict_critical_gain(N::Int, alpha::Float64; n_samples::Int=1000)`).

The curves in the graph show mean across 10 trials - Add shaded regions to denote +-1 standard deviation.

## Parameters
- N: 1000
- T: 3000, number of steps
- K: 100, number of last steps to calculate exponents


# Figure 3B

## Description
Lyapunov dimension as function of thegain value, for 3 different alphas: [1.0, 1.5, 2.0].
Use `compute_lyapunov_dimension` and `extract_lyapunov_spectrum`.

## Parameters
- gains: log-scaled. 10^-1 to 10^1
- N: 1000
- T: 2950, number of steps
- K: 50, number of last steps to calculate exponents


# Figure 3C

## Description
Participation ratio as function of thegain value, for 3 different alphas: [1.0, 1.5, 2.0].
Use `compute_participation_ratio` and the recorder `create_full_trajectory_recorder`.

## Parameters
- gains: log-scaled. 10^-1 to 10^1
- N: 1000
- T: 2900 + N + 50 = 3950
- K: N + 50 = 1050, number of last steps to record trajectory


# Figure 4
Same as figure B, but with additional alpha=0.5. 

## Parameters
- N: (A) 1000, (B) 3000, (C) 10000
- alphas: [0.5, 1.0, 1.5, 2.0]


# Figure 5

# Description
Replication of figure 4 under small i.i.d Gaussian noise drive (variance = 0.01) sampled at each timestep.
Use `run_simulation!` with `inputs=make_white_noise_input()`. The curves in the graph show mean across 10 trials - Add shaded regions to denote +-1 standard deviation. g* values in dashed lines.

## Parameters
- N: (A) 1000, (B) 3000, (C) 10000
- alphas: [0.5, 1.0, 1.5, 2.0]


# Figure 6A
Same as 3A, but with noisy input. 
Use `run_simulation!` with `inputs=make_white_noise_input()`.


# Figure 6B
Same as 3B, but with noisy input. 
Use `run_simulation!` with `inputs=make_white_noise_input()`.


# Figure 6C
Same as 3C, but with noisy input. 
Use `run_simulation!` with `inputs=make_white_noise_input()`.


# Figure 9
Robustness of MLE in fig 4 (including alpha=0.5). Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

The curves in the graph show mean across 3 trials - Add shaded regions to denote +-1 standard deviation.
Note: this is the NO-INPUT case.

## Parameters
- N: 1000

Panel A:
- K: 100  (original)
- T: 3000 (original)

Panel B:
- K: 150  (longer)
- T: 3000 (original)

Panel C:
- K: 100  (original)
- T: 4000 (longer)


# Figure 10
Robustness of MLE in fig 5 (including alpha=0.5). Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

The curves in the graph show mean across 3 trials - Add shaded regions to denote +-1 standard deviation.
Note: this is the NOISY-STIMULUS case.

## Parameters
- N: 1000

Panel A:
- K: 100  (original)
- T: 3000 (original)

Panel B:
- K: 150  (longer)
- T: 3000 (original)

Panel C:
- K: 100  (original)
- T: 4000 (longer)


# Figure 11
Robustness of PDF in fig 3A. Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

The curves in the graph show mean across 3 trials - Add shaded regions to denote +-1 standard deviation.
Note: this is the NO-INPUT case.

## Parameters
Panel A:
- K: 100  (original)
- T: 3000 (original)
- N: 3000 (larger)

Panel B:
- K: 150  (longer)
- T: 3000 (original)
- N: 3000 (original)

Panel C:
- K: 100  (original)
- T: 4000 (longer)
- N: 3000 (original)


# Figure 12
Robustness of PDF in fig 3A. Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

The curves in the graph show mean across 3 trials - Add shaded regions to denote +-1 standard deviation.
Note: this is the NOISY-STIMULUS case.

## Parameters
Panel A:
- K: 100  (original)
- T: 3000 (original)
- N: 3000 (larger)

Panel B:
- K: 150  (longer)
- T: 3000 (original)
- N: 3000 (original)

Panel C:
- K: 100  (original)
- T: 4000 (longer)
- N: 3000 (original)


# Figure 13
Robustness of Lyapunov Dim in fig 3B. Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

Note: this is the NO-INPUT case.

## Parameters
Panel A:
- K: 50   (original)
- T: 2950 (original)
- N: 3000 (larger)

Panel B:
- K: 100  (longer)
- T: 2950 (original)
- N: 1000 (original)

Panel C:
- K: 50  (original)
- T: 3950 (longer)
- N: 1000 (original)


# Figure 14
Robustness of Lyapunov Dim in fig 3B with stimulus. Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

Note: this is the NOISY-STIMULUS case.

## Parameters
Panel A:
- K: 50   (original)
- T: 2950 (original)
- N: 3000 (larger)

Panel B:
- K: 100  (longer)
- T: 2950 (original)
- N: 1000 (original)

Panel C:
- K: 50  (original)
- T: 3950 (longer)
- N: 1000 (original)


# Figure 15
Robustness of PR in fig 3C. Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

Note: this is the NO-INPUT case.

## Parameters
Panel A:
- K: 1050 (original)
- T: 3950 (original)
- N: 3000 (larger)

Panel B:
- K: 1100 (longer)
- T: 3950 (original)
- N: 1000 (original)

Panel C:
- K: 1050 (original)
- T: 4950 (longer)
- N: 1000 (original)


# Figure 16
Robustness of PR in fig 3C. Each of the panels A,B,C present different parameters.
The title of each panel should present the used values.

Note: this is the NOISY-STIMULUS case.

## Parameters
Panel A:
- K: 1050 (original)
- T: 3950 (original)
- N: 3000 (larger)

Panel B:
- K: 1100 (longer)
- T: 3950 (original)
- N: 1000 (original)

Panel C:
- K: 1050 (original)
- T: 4950 (longer)
- N: 1000 (original)
