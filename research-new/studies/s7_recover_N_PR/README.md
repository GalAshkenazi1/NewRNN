# s7_recover_N_PR — can random subsets of the recorded units tell us N and PR(N)?

```
python3 src/check_s7.py                      # 7 checks on synthetic data            (seconds)
python3 src/run_s7.py                        # N = 500-4000, CPU -> results/         (~17 min, 4 workers)
python3 src/run_s7.py --smoke                # tiny end-to-end run -> results/smoke/
python3 src/analyze_s7.py > logs/analysis.txt
python3 src/plots.py [alpha N g]             # figures; default example network: 2.0 4000 2.0

python3 src/run_bigN.py --check              # GPU step == numpy step on the same W
python3 src/run_bigN.py                      # N = 1000-32000, GPU -> results/bigN/   (~1 h)
python3 src/analyze_s7.py bigN > logs/analysis_bigN.txt
python3 src/plots.py --res bigN              # default example network: 2.0 32000 2.0
```

Python (numpy / scipy / pandas / matplotlib), plus one Julia script (`src/sim_gpu.jl`, CUDA.jl from
the project environment) that runs the large-N dynamics on the GPU. The network model is the
project's: `x(t+1) = tanh(W x(t) + noise)`, `W = g · N^(-1/α) · (SαS draws)`,
`g = (g/g*) / ρ(W0)`.

**Large-N results are in [their own section](#large-n-up-to-32000) below.** Short version: the
first four findings hold unchanged up to N = 32,000. One new thing matters at large N: the
**recording length**.

## Naming

This study follows the project's letters, not the ones in the notes (25 Nov 2026):

| here | in the notes | meaning |
|---|---|---|
| N | N | network size |
| **K** | M | number of **recorded** units |
| **M** | m | **subset** size, drawn from the K recorded units |
| X | X | number of random subsets per M |

## The idea being tested

From the notes: record K units for T time steps. For each subset size M < K, draw X random
subsets of M recorded units, compute PR = tr(C)²/tr(C²) of each subset's correlation matrix, and
average 1/PR. Then fit

```
I.   mean(1/PR(M)) = (1/M) · (1 + (M−1) / PR(N))                       assumes N ≫ PR(N)
II.  mean(1/PR(M)) = (1/M) · (1 + (M−1)/(N−1) · (N/PR(N) − 1))        exact
```

Formula I is meant to give PR(N), and formula II both N and PR(N).

**Averaging 1/PR (and not PR) is the right choice. It makes formula II exact, not an
approximation.** With every unit scaled to variance 1, `1/PR(M) = (1 + (M−1)·c̄)/M`, where c̄
is the average squared correlation over the pairs in the subset. This is a straight line in c̄,
so averaging it over subsets just averages c̄. Every pair of recorded units is equally likely to
land in a random subset, so the average of c̄ is exactly the recorded units' own value c at
every M. (`check_s7.py` checks 1 and 2.)

One small note on the sketch in the notes: the curve that rises toward PR(N) is
`1 / mean(1/PR)`, the harmonic mean of PR. The quantity `mean(1/PR)` itself falls toward
`1/PR(N)`. Figure 1a plots the rising version.

## What was run

36 networks: α ∈ {2, 1.5, 1} × N ∈ {500, 1000, 2000, 4000} × g ∈ {0.9, 1.2, 2.0} × g*_eig. Each
network was driven by input noise σ = 0.01, as in Q1 v1, so that the g = 0.9 networks also have
activity. Each was run for 1000 warm-up steps and then recorded for T = 10,000 steps. "True
PR(N)" is the correlation-based PR of **all** N units over those same 10,000 steps. Across the
36 networks, PR(N)/N ranges from 0.001 to 0.95. No unit was ever constant.

For each network and each K ∈ {25, 50, 100, 200, 400} (only K < N), there are **20 recordings**,
each a different random choice of which K units the "electrode" sees. Each recording runs the
algorithm from the notes: M = 2, 4, 8, … < K, with X = 50 subsets per M. That gives 3600
recordings in all. Formula I has a closed-form fit. Formula II is fitted by least squares on
relative error, with N ≥ K and starting guess N = 5K, PR = PR(K).

## Results

### 1. Formula II cannot find N. The data fix one number, not two.

Both formulas depend on the data only through `c = (N/PR(N) − 1)/(N − 1)`, the average squared
correlation. Any pair (N, PR(N)) that gives the same c gives **exactly the same predicted curve**.
The fit therefore has a valley, not a minimum (Figure 1c). The valley is the line
`PR(N) = N / (1 + (N−1)·c)`. It passes through the truth, and it also passes through
(K, PR(K)): the recorded units themselves, treated as a whole network.

- Across all 3600 recordings, the misfit at the fitted point, at (true N, matching PR), and at
  (K, PR(K)) differ by at most 5 parts in 10¹¹. That is rounding error.
- The fit stops wherever it lands on the valley first, which is close to where it started.
  Fitted N is 0.84–1.00 × the starting guess in 80% of recordings. Its correlation with the true
  N is −0.4, the wrong sign (Figure 2c).

This is not a fitting problem. A better optimiser, more subsets or longer recordings will not fix
it. Picking random subsets of the K recorded units can only tell you about those K units. A
random sample of 200 units from a network of 1000 and one from a network of 10,000, with the same
average squared correlation, look identical to this procedure. **N has to come from outside the
recording**: cell counts, anatomy, or a model of how c depends on N.

### 2. Formula I returns 1/c, the "infinitely large network" value. That equals PR(N) only when PR(N) ≪ N.

Formula I's fitted number is the level the curve would approach if M could grow forever. The real
curve stops at M = N, below that level (Figure 1a: 998 against a true 807). The overestimate is
exactly `1 / (1 − PR(N)/N)`, and the simulations follow that line (Figure 2b):

| PR(N)/N | networks | formula I overestimate (median, range) |
|---|---|---|
| below 1% | 7 | 0.3% (−0.8 … 1.3%) |
| 1–5% | 5 | 1.2% (0.7 … 2.1%) |
| 5–20% | 12 | 17% (7 … 26%) |
| above 20% | 12 | 58% (24% … 20×) |

The assumption in the notes is "N ≫ PR(N)". The table shows it needs to hold to within a few
percent. 24 of the 36 networks have PR(N)/N above 5%. Chaotic Gaussian networks (α = 2,
g = 2 × g*) sit at PR(N)/N ≈ 0.15–0.20 at every N from 500 to 4000. Their dimension grows in
step with N, so making the network bigger does not make the assumption hold.

### 3. If N is known, PR(N) comes back well

Plug the fitted c and the known N into `PR(N) = N / (1 + (N−1)·c)` (Figure 2d). This is the
same as reading the fitted formula-I curve at M = N. Typical error, over all networks and
recordings:

| K recorded | typical error (median) | 9 in 10 recordings within |
|---|---|---|
| 25 | 12% | 54% |
| 50 | 7% | 35% |
| 100 | 5% | 23% |
| 200 | 3% | 16% |
| 400 | 1.5% | 9% |

There is no systematic lean up or down: the median signed error is within ±1.2% at every K.
Heavy tails make it noisier. At K = 200 the typical error is 1.1% at α = 2 and about 5% at
α = 1.5 and α = 1 (Figure 3a). The error comes from **which** K units happened to be recorded,
not from the subsets.

### 4. The subsets add nothing beyond PR of all K recorded units

The c fitted from the subset curve matches `c = (K/PR(K) − 1)/(K − 1)`, computed from all K
recorded units at once with no subsets. The typical difference is 0.5% at K = 200 and 1.4% at
K = 25 (Figure 3c). The remaining difference is only the randomness of drawing 50 subsets. So
the whole algorithm collapses to three lines:

```
PR_K = PR of all K recorded units
c    = (K / PR_K − 1) / (K − 1)
PR_N = N / (1 + (N − 1) · c)          # needs N
```

The subset curve is still a useful check: when the recorded units are a random sample, it must
follow the one-number curve (Figure 1b is a straight line). A recording whose curve bends away
from it is telling you the units are **not** a random sample. Spatially clustered electrodes
would do that, which is the same point study 6 makes for Aim 2.

## Large N (up to 32,000)

### What was run

`run_bigN.py` repeats the same experiment on **54 networks**: α ∈ {2, 1.5, 1} ×
N ∈ {1000, 2000, 4000, 8000, 16000, 32000} × g ∈ {0.9, 1.2, 2.0} × g*. The K values, the 20
recordings per K, X = 50, the M ladder, the fits, T = 10,000 recorded steps and σ = 0.01 are all
unchanged, for 5400 recordings in all. Three things had to change to make N = 32,000 affordable:

- **The dynamics run on the GPU** (`sim_gpu.jl`, single precision): about 1–2 minutes for
  11,000 steps at N = 32,000. `run_bigN.py --check` confirms that the GPU step equals numpy's
  W·v to 1.5 parts per million. It would be off by 230% if W were read transposed.
- **g\* uses an iterative eigenvalue solver** (ARPACK), not the full eigenvalue routine. It agrees
  with the full routine to within 6 parts per million at N = 4000 and 8000.
- **The N × N correlation matrix is never built.** PR(N) comes from the smaller time × time
  matrix instead (same number exactly, check 6).

One measurement was added. **"Split-halves" PR(N)** is the whole network's PR computed by
multiplying each pair's correlation in the first half of the recording by the same pair's
correlation in the second half, instead of squaring a single estimate. A squared correlation
from T samples is pushed up by about 1/T of pure sampling noise. The two halves have independent
noise, so their product is not pushed up. Split-halves PR(N) therefore estimates what a much
longer recording would show (check 7).

### Findings 1, 2 and 4 hold unchanged at every N

| | small N (500–4000) | large-N run (1000–32,000) |
|---|---|---|
| misfit along formula II's valley, largest relative difference | 5e-11 | 6e-11 |
| fitted N ÷ starting guess (10th–90th percentile) | 0.84–1.00 | 0.82–0.99 |
| fitted c vs c from PR(K) alone, K = 200 (median) | 0.5% | 0.3% |
| formula I overestimate follows 1/(1 − PR(N)/N) | yes | yes, at every N |

**A bigger network does not rescue formula I.** The fraction PR(N)/N does not shrink as N grows.
Its median over the 9 settings is 0.11–0.16 at every N from 1000 to 32,000 (Figure 4a). So
formula I's overestimate stays at about 13–22% at every size (Figure 4c).

**If N is known, the estimate keeps working even when K is a tiny fraction of the network.** With
K = 200 out of 32,000 units (0.6%), it lands within 1.7% (median) of the plain PR(N) computed
from all 32,000 units (Figure 4d).

### New at large N: the recording length sets a ceiling

Every squared correlation is pushed up by about 1/T. The formulas then multiply c by N, so at
large N that small push becomes large. Across all 54 networks, to within 1.5%:

```
1 / PR(N) measured from T steps  =  1 / PR(N) of a very long recording  +  1 / T
```

**A T-step recording cannot show a dimension much above T, however many units the network has.**
This matters once PR(N) is no longer small compared with T:

| N | plain PR(N) understates split-halves PR(N) by (median, worst) | plain N-known estimate ÷ split-halves PR(N) (median, worst) | split-halves N-known estimate, typical error |
|---|---|---|---|
| 1000 | 1.02×, 1.09× | 0.97, 0.77 | 2.8% |
| 4000 | 1.06×, 1.29× | 0.94, 0.53 | 3.5% |
| 8000 | 1.12×, 1.77× | 0.86, 0.51 | 3.2% |
| 16,000 | 1.34×, 2.31× | 0.75, 0.35 | 2.9% |
| 32,000 | 1.70×, 3.99× | 0.59, 0.21 | 3.2% |

(K = 200, medians over 20 recordings. The worst case is α = 1, g = 0.9 × g*, N = 32,000: plain
PR(N) = 7,492, split-halves PR(N) = 29,882, i.e. the units are almost independent.)

What this means for the method:

- **The plain estimate faithfully recovers the plain PR(N)** (Figure 4d). But at large N, the
  plain PR(N) is a statement about the recording length, not about the network (Figure 4e).
- **The fix is cheap:** compute c from split halves of the K recorded units instead of squaring
  one estimate. The N-known estimate then lands within about 3% (median) of the split-halves
  PR(N) at every N, with no lean up or down (median signed error +0.3% at N = 32,000; Figure 4f).
  The cost is more noise in the most high-dimensional networks: 1 recording in 10 is off by
  more than 24% at N = 32,000.
- The rule above also suggests simply subtracting 1/T from c. That works only when successive
  time steps are close to independent, as they are here. Slow dynamics would need an effective
  T that is smaller than the number of steps. Split halves needs no such correction.

## Checks (`logs/checks.txt`)

| # | check | result |
|---|---|---|
| 1 | PR from eigenvalues equals K/(1+(K−1)c) | difference 0 |
| 2 | mean of 1/PR over 20,000 random subsets equals formula II with the recorded c, at M = 4, 16, 64 | within 1.4 standard errors |
| 3 | formula II predicts the same curve for N = K, 500, 5000, 10⁶ on the valley line | differences 4e-16 |
| 4 | formula I recovers c from noise-free data | to 2e-16 |
| 5 | formula II on noise-free data from a true N = 2000 network, 4 starting guesses | ends at N = 120, 972, 1921, 90141, all with the right c |
| 6 | (large N) sum of squared correlations through the time × time matrix equals the unit × unit one | difference 1e-16 |
| 7 | (large N) independent white-noise units, true PR = 400, T = 2000: split halves removes the 1/T push | plain PR 334, split-halves PR 400 |
| GPU | `run_bigN.py --check`: GPU step vs numpy on the same W | 1.5e-6 (transposed W: 2.3) |

## Limits

1. **One network per condition.** The 20 recordings per network measure the spread due to which
   units were recorded, not the spread between networks.
2. **"True PR(N)" is measured on the same 10,000 steps.** Finite recording length biases every
   squared correlation upward by about 1/T. The bias is identical in the truth and in the
   estimate, so the test is "recover what recording all N units for this long would give", not
   the infinite-time value. Up to N = 4000 the difference is small (median 2–6%). At larger N
   it dominates; see [the large-N section](#new-at-large-n-the-recording-length-sets-a-ceiling).
   Split-halves PR is itself an estimate (two halves of 4950 steps each), not the infinite-time
   value.
3. **Driven networks** (σ = 0.01), so the g = 0.9 × g* rungs have activity. The algebra in
   results 1, 2 and 4 does not depend on the dynamics.
4. **Correlation-based PR only**, as in the notes. Covariance-based PR does not obey the
   one-number identity when unit variances differ, and fails badly for α < 2 (study 6).
5. Plain PR, not the project's split-block PR (except for the split-halves columns of the
   large-N run).
6. The large-N run simulates in single precision on the GPU, and its W uses a different random
   stream from the small-N run, so the two runs' networks are not the same matrices. Their
   overlapping sizes (N = 1000–4000) give the same picture. The GPU run is reproducible to the
   precision of the printed numbers, not bit for bit.

## Using it on other data

```python
import numpy as np
from s7lib import corr_matrix, subset_draws, m_ladder, fit_I, pr_from_c
C = corr_matrix(A)                         # A: K units × T time steps
M = m_ladder(C.shape[0])
d = subset_draws(C, M, X=50, rng=np.random.default_rng(0)).mean(axis=1)
P_inf, c = fit_I(M, d)                     # P_inf = 1/c: formula I's 'PR(N)'
PR_N = pr_from_c(N, c)                     # only if N is known
```

## Output

```
results/
  networks.csv      one row per network: rho(W0), g, true PR(N), c(N), PR(N)/N, silent units, run time
  recordings.csv    one row per (network, K, recording): PR(K), c(K), fitted c, formula I's estimate,
                    formula II's (N, PR(N)) and misfit, the misfit at two other valley points,
                    PR(N) with N given
  examples/*.npz    per network: subset draws for one K = 200 recording and for the whole network
  meta.json         configuration
  figures/
    fig1_example    one network: (a) the curve from the notes, (b) the same data as a straight
                    line, slope c, (c) formula II's misfit over (N, PR(N)): a valley, not a point
    fig2_recovery   all 36 networks at K = 200: formula I vs truth, formula I's overestimate vs
                    PR(N)/N, formula II's N vs true N, PR(N) with N given vs truth
    fig3_vs_K       error vs K: N given, formula I, and fitted c vs c from PR(K)
  bigN/             the large-N run (N = 1000-32000): same files and figures 1-3, plus
    networks.csv      ... + PR_N_split, c_N_split (split halves), rho_cached
    recordings.csv    ... + c_K_split, P_I_split, P_Nknown_split, PR_N_split
    figures/fig4_vs_N   against N: PR(N)/N, how much T = 10,000 understates PR(N), formula I's
                        overestimate, and the N-known estimate with plain and split-halves c
  bigN_rho_cache.csv  rho(W0) for 3 networks measured in an interrupted first attempt (W0 is fixed
                      by its seed, so these are reused instead of re-running the slow ARPACK step)
logs/  checks.txt  run_s7.log  analysis.txt  plots.txt
       run_bigN.log  analysis_bigN.txt  plots_bigN.txt  run_bigN_first_attempt.log
```
