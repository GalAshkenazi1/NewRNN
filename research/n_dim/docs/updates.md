# Updates after talk w/ Aviv

## GPU vs CPU
1. check for different Ns what\s teh runtime ration on CPU vs GPU
2. decide whether we should run the code on parallel CPU or line GPU

## Slow mode mass metrics - V
- KDE is not a desireable approach 
- we should regard thoe metrics and instead:

## Slow mode metrics - V
- chnage the Threshold to obtain more descriptive stats
- another metric - "flip the role": what threshold holds 50% of the spectrum?
- visualize the spectrum itself (histogram)

## Weights - V
1. observe the actual weights' eigenvalues in the complex plane (compare to circular law)
2. consider this as "side" project

## Visualization of dim(g_ratio)
- fixate N and plot dim(g_ratio) for different alpha - alpha=2 should show higher slope
- consider always: plot graphs per N (where x-axis is g_ratio)

## Heatmaps - V
- consider coloring on log-scale

## PR normalization
1. take the pr_n vs n on log-log scale
2. compute slope (linear)
3. use slope b as N^b normalization for PR

Q: check for different g_ratios and alphas

Sanity check: PR_n(N) shold be parallel to the x-axis

now we can factor out N dependency...

## N seeds
- we should rememer that 5 seeds are not enough for robustness. later on we'll use more...

## Big-N sweep (from cont.md) - V
- N=1258 done, N=1587 in progress (tmux `big_n_1587`)
- Log-uniform grid: 250 × 4^(k/6); next values after 1587: N=2000, 2520, 3175, ~4000, ~5000
- 0.01-step g_ratio refinement: ~21 g_ratio values over [0.9, 1.1], tighter than current 0.025 step — follow-up after big-N sweep

## Neuron subsampling (from cont.md)
- Study how dimensionality metrics depend on K when subsampling K of N neurons (not timesteps, not the network size N itself)

## Driven dynamics (from cont.md)
- Run with external input (driven/forced dynamics) — as opposed to autonomous dynamics studied so far

## Biological alpha — literature review (from cont.md)
- What alpha values are relevant for biological neural networks?
- Search weight/synaptic strength distributions, maybe per brain area (range ~1.3–2.0)
- Not started