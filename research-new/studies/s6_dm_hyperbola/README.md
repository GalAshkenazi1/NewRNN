# s6_dm_hyperbola — is D(M) just one number per network?

```
python3 src/hyperbola.py                     # Q1 v1 (all alphas)      -> results/            (~10 s)
python3 src/hyperbola.py <q1 run dir>        # any other Q1 run        -> results/<run name>/
```

**No new simulation.** Everything is read off the Q1 v1 combined run
(`q1_dimensionality/v1/results/conj/a1-a2/metrics.csv`): 8 alphas × 8 networks × 14 gain steps × 9
values of M × 10 random subsets per M. Python only (numpy/pandas/matplotlib).

## The question

For correlation-based PR there is an exact identity. Scale each neuron to variance 1, so the M×M
correlation matrix has 1s on the diagonal and the pairwise correlations ρᵢⱼ elsewhere. Then

```
PR = (sum of diagonal)² / (sum of every entry squared) = M² / (M + Σ_{i≠j} ρᵢⱼ²) = M / (1 + (M−1)·c̄)
```

where c̄ is the average squared correlation over the pairs in the sample. When the M neurons are
drawn at random, every pair in the sample is a random pair of the whole network, so on average c̄
equals the whole network's value c **at every M**. That predicts

```
D(M) ≈ M / (1 + (M−1)·c),      c = (N/D(N) − 1)/(N − 1)
```

which uses only the full network's D(N) — no fitting. Covariance-based PR needs a second number,
how unequal the neurons' variances are (Recanatesi et al. 2022, supplement eq. 16, after
Dahmen et al. 2020):

```
D(M) ≈ M / (a + (M−1)·b),      a = mean(v²)/mean(v)² ≥ 1   (a = 1 when all variances are equal)
```

If these hold, the whole D(M) curve of a network carries one number (correlation-based) or two
(covariance-based), and its *shape* cannot differ between regimes — only those numbers can.

## What is compared

For each network: average D over the 10 random subsets at each M, then compare with

| model | metric | how the prediction is made |
|---|---|---|
| one-number | `pr_pear_sb` (correlation-based, split-block) | c read off M = N, no fit |
| one-number | `pr_cov_sb` (covariance-based, split-block) | same, i.e. pretending a = 1 |
| two-number | `pr_cov_sb` | a and b fitted to all 9 M values (least squares on relative error) |

"Miss" = measured / predicted − 1. Figures show the miss **averaged over the 8 networks** (the part
that repeats from network to network); `results/misses.csv` also gives the spread between networks.

Three checks run first (`logs/analysis.txt`): the identity on synthetic data (eigenvalue PR vs the
formula: 2e-16), the random-subset average of c̄ on synthetic data (within 0.2% of the full value at
M = 8, 32, 128), and that M = N is the same neurons in all 10 subsets (spread exactly 0).

## Results

Largest network-averaged miss over all 14 gain steps and all M (%):

| α | correlation-based, one number | covariance-based, one number | covariance-based, two numbers |
|---|---|---|---|
| 1.00 | 1.2 | 78.5 | 59.5 |
| 1.50 | 3.6 | 74.4 | 50.7 |
| 1.75 | 4.3 | 17.0 | 19.8 |
| 1.80 | 5.2 | 18.1 | 15.2 |
| 1.85 | 5.1 | 18.6 | 25.6 |
| 1.90 | 3.0 | 19.3 | 14.9 |
| 1.95 | 4.0 | 13.1 | 8.1 |
| 2.00 | 1.7 | 4.0 | 1.9 |

**Correlation-based: one number describes the whole curve.** 92.5% of all (α, gain, M) cells miss by
less than 2%, 99.8% by less than 5%. For a single network the median miss is under 1% at every M.
Single networks occasionally miss by 10–25% at M = 8–32, but in both directions and not repeated
across networks: that is which 10 subsets happened to be drawn, not a bend in the curve. Naive
correlation-based PR (`pr_pear`) behaves the same.

**Covariance-based: it fails with heavy tails, and the reason is a few neurons.** At α = 2 the two
numbers fit (≤ 1.9%). As α drops, the fitted unevenness *a* rises (median 1.01 at α = 2, 1.54 at
α = 1.5, 2.51 at α = 1), and even two numbers stop working. The per-subset values show why — α = 1,
gain step "u = 0.5", network 1, nested subsets:

| M | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2000 |
|---|---|---|---|---|---|---|---|---|---|
| covariance-based D, subset 1 | 1.6 | 2.3 | 5.2 | 11.3 | **1.4** | 1.8 | 2.8 | 5.4 | 11.8 |
| correlation-based D, subset 1 | 8.0 | 16.0 | 31.5 | 62.3 | 121.0 | 213.4 | 362.1 | 550.1 | 695.7 |

Going from 64 to 128 neurons adds one neuron whose variance dwarfs the rest, and covariance-based D
collapses from 11.3 to 1.4. Whether a random subset catches such a neuron decides its D, so the
average over 10 subsets is a noisy, non-monotonic curve that no smooth formula follows. The same
subsets give a smooth correlation-based curve because every neuron is scaled to variance 1 first.

## What this means for Q1

1. **The shape of correlation-based D(M) carries no information beyond D(N).** A saturating fit
   returns D∞ ≈ 1/c and M½ ≈ D∞ − 1, so they are not two independent numbers. A power-law fit
   only re-describes the same hyperbola over a limited range. Regime information has to come from
   how c changes with gain (the D-vs-gain figures), not from the form of D(M).
2. **Covariance-based D(M) at α < 2 is dominated by the variance tail**, i.e. by which neurons were
   sampled, not by the dynamics. Either report it with its subset-to-subset spread and many more
   subsets, or treat it as a measure of variance unevenness rather than of dimensionality.
3. The interesting departures from the hyperbola are therefore expected **in spatial sampling**
   (Aim 2), where nearby neurons are more correlated, so c̄ really does change with the window —
   not in random sampling.

## Limits

1. **v1 is the driven dataset** (input noise σ = 0.01). The identity and the random-pair argument
   do not depend on the drive. On the partial autonomous run (`v2_autonomous`, α = 2, 110 of 144
   networks done at the time of writing) the largest misses are 1.8% (correlation, one number) and
   1.1% (covariance, two numbers). Rerun on it when the sweep finishes.
2. **Only 10 subsets per M**, and they are nested (subset r at M = 128 contains subset r at
   M = 64), so misses at neighbouring M within a network are not independent.
3. The two-number fit uses all 9 M values including M = N, so its misses are fit residuals, not
   out-of-sample predictions. At α = 1 the fitted a is sometimes < 1 (impossible for the real
   quantity), another sign that the formula does not describe those curves.
4. Split-block PR is not exactly the plain formula (its two blocks are not each scaled to trace M),
   so the correlation-based identity is approximate for `pr_pear_sb` and exact for `pr_pear`; the two
   give the same results here.

## Output

```
results/
  per_network.csv     one row per (α, network, gain step): c (correlation-based), a, b, D∞ = 1/b,
                      M½ = a/b − 1 (covariance-based), largest miss for each model
  misses.csv          one row per (α, gain step, M, model): network-averaged miss %, spread
                      between networks, number of networks
  figures/hyperbola_alpha_<α>.png|pdf    one per α: (a) M/D − 1 vs M − 1, (b) correlation-based
                      D(M) vs prediction, (c) covariance-based D(M) vs two-number fit,
                      (d)–(f) miss heatmaps on one shared ±20% scale
  figures/hyperbola_summary.png|pdf      largest miss per (α, gain step) for each model, and the
                      fitted variance unevenness a
```
