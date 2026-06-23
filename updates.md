# Updates after talk w/ Aviv

## GPU vs CPU
1. check for different Ns what\s teh runtime ration on CPU vs GPU
2. decide whether we should run the code on parallel CPU or line GPU

## Slow mode mass metrics
- KDE is not a desireable approach 
- we should regard thoe metrics and instead:

## Slow mode metrics
- chnage the Threshold to obtain more descriptive stats
- another metric - "flip the role": what threshold holds 50% of the spectrum?
- visualize the spectrum itself (histogram)

## Weights 
1. observe the actual weights' eigenvalues in the complex plane (compare to circular law)
2. consider this as "side" project

## Visualization of dim(g_ratio)
- fixate N and plot dim(g_ratio) for different alpha - alpha=2 should show higher slope
- consider always: plot graphs per N (where x-axis is g_ratio)

## Heatmaps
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