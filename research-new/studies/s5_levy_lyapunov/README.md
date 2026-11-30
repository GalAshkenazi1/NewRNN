# s5_levy_lyapunov: can Clark's (2026) Lyapunov-spectrum theory be extended to heavy-tailed (SαS) couplings?

```
python3 src/theory.py                  # formula [L14] on the (α, g) grid      -> results/theory_results.json   (~15 min)
python3 src/sim.py                     # 126 networks, N = 1k/2k/4k, top 8     -> results/sim_results.jsonl     (~1.5 h, 18 cores)
python3 src/compare.py                 # table + figure                        -> results/comparison.csv, edge_vs_sim.png
python3 src/bigN.py                    # N = 8k/16k/32k, multithreaded BLAS    -> results/bigN_results.jsonl    (~30 min)
python3 src/annealed.py                # same model, W redrawn every step      -> results/annealed_results.jsonl
python3 src/shorttime.py 1.5 1.5 4000  # growth of a random perturbation, first 25 steps -> results/shorttime_results.jsonl
python3 src/plot_N.py                  # -> results/lambda_vs_N.png
```

Python only (numpy/scipy). It does not use `HeavyRNN.jl`, but it uses the same model and weight convention:
$r(n+1)=\tanh(Wr(n))$, $W=gN^{-1/\alpha}X$, with $X$ drawn by the same Chambers–Mallows–Stuck formula as
`make_symmetric_stable_sampler`. At α = 2 that $X$ has variance 2, so your g there is Clark's $g/\sqrt2$.

**The math is in [`derivation.md`](derivation.md).** This page is the summary and the numerical check.

## The question

Clark (arXiv:2610.12426, `research-new/deliberates/clark 2026.pdf`) computes the full Lyapunov spectrum of a random
Gaussian rate network at large N. The study has three parts:

1. Go through the proof.
2. Find which steps need Gaussian couplings.
3. Extend the theory to symmetric α-stable couplings.

## Answers in brief

**1. The proof** has three parts (derivation.md §1):

- **Exact counting identity, at any N and for any couplings.** The fraction of exponents below s equals the trace of
  a one-step response of the "minimum-norm" tangent trajectory. That response is the projector onto the directions that
  shrink after shifting all exponents down by s.
- **Exact rewrite.** The identity is restated as a forward–backward system with a small regularizer η.
- **Cavity calculation at large N.** It reduces everything to one neuron with two memory kernels, fixed
  self-consistently. The main assumption is that N → ∞ can be taken before η → 0.

Your model $r\to\tanh(Wr)$ is Clark's leak-free case (δ = 1) after a linear change of variables, so the exponents are
identical.

**2. Gaussian-only steps** (derivation.md §2, full table). Parts 1–2 hold for any coupling distribution. Everything
Gaussian-specific is in the cavity step, and it always comes from the same source: with Gaussian couplings every sum
over N neurons becomes a fixed number. With α < 2:

- A neuron's input is a heavy-tailed process, not a Gaussian one.
- Sums of *squared* couplings are dominated by a few large terms and stay random from neuron to neuron.
- The largest of a neuron's couplings is O(1), so "the network responds linearly to one neuron" fails for its strong
  partners.

Also Gaussian-specific: the circular law (Appendix A) and Price's theorem (Appendix B). One step survives for a
different reason. The input–output reaction terms still vanish, because $J_{ij}$ and $J_{ji}$ are independent.
"Symmetric" in SαS refers to the distribution, not to the matrix.

**3. The heavy-tailed theory** (derivation.md §3):

- Each neuron's couplings form a Poisson cloud with density $\propto|J|^{-1-\alpha}$.
- Clark's two deterministic kernels become **random, neuron-specific sums over that neuron's strong partners**.
- Self-consistency becomes a fixed-point equation for a whole *distribution*, solvable by "population dynamics".
- A neuron's strong *downstream* partners are driven by it, a coupling Clark can drop and we cannot.
- It reduces to Clark exactly at α = 2. With frozen gains it reduces to the known heavy-tailed eigenvalue law
  (Bordenave–Caputo–Chafaï).
- For your model (δ = 1), the upper edge of the spectrum reduces to a **one-dimensional integral**, [L14] in
  derivation.md. Fixed couplings make the path operator rank one, which is what makes this possible.

Side result (derivation.md §3.2): the heavy-tailed activity equation reproduces the $(\ln N)^{-1/\alpha}$ scaling of
your `predict_critical_gain` threshold. That threshold reads as "the gain at which the N = ∞ active state contains
about one saturated neuron".

## What the simulations say

### Top exponent vs gain, N = 1k/2k/4k

![top exponent vs gain](results/edge_vs_sim.png)

The figure plots the top Lyapunov exponent per step against gain. Solid line: formula [L14] at N = ∞. Markers:
simulations (two networks each, averaged; 4000 steps after 1500 burn-in). Dashed: formula [L14] fed the input size
measured in the N = 4000 simulation instead of the predicted one. It lies on top of the solid line, so the gap below is
not coming from the activity part of the theory.

| α | g | sim N=1000 | sim N=2000 | sim N=4000 | formula [L14] |
|---|---|---|---|---|---|
| 2 | 0.3 | -0.840 | -0.843 | -0.849 | -0.857 |
| 2 | 0.5 | -0.325 | -0.326 | -0.334 | -0.347 |
| 2 | 0.75 | -0.007 | -0.000 | -0.000 | 0.001 |
| 2 | 1 | 0.048 | 0.049 | 0.048 | 0.049 |
| 2 | 1.5 | 0.174 | 0.175 | 0.175 | 0.175 |
| 2 | 2 | 0.283 | 0.286 | 0.285 | 0.285 |
| 2 | 3 | 0.455 | 0.457 | 0.458 | 0.458 |
| 1.5 | 0.3 | -0.293 | -0.030 | -0.035 | 0.395 |
| 1.5 | 0.5 | 0.026 | 0.011 | 0.018 | 0.102 |
| 1.5 | 0.75 | 0.056 | 0.106 | 0.103 | 0.186 |
| 1.5 | 1 | 0.151 | 0.151 | 0.176 | 0.274 |
| 1.5 | 1.5 | 0.263 | 0.278 | 0.300 | 0.421 |
| 1.5 | 2 | 0.359 | 0.369 | 0.388 | 0.536 |
| 1.5 | 3 | 0.491 | 0.503 | 0.523 | 0.705 |
| 1 | 0.3 | -0.004 | 0.005 | 0.002 | 0.181 |
| 1 | 0.5 | 0.083 | 0.044 | 0.132 | 0.286 |
| 1 | 0.75 | 0.082 | 0.173 | 0.195 | 0.372 |
| 1 | 1 | 0.192 | 0.224 | 0.239 | 0.438 |
| 1 | 1.5 | 0.272 | 0.300 | 0.315 | 0.532 |
| 1 | 2 | 0.312 | 0.339 | 0.365 | 0.603 |
| 1 | 3 | 0.376 | 0.408 | 0.439 | 0.701 |

At α = 2, g ≤ 0.5 the network is silent, and the formula is just $\log(\sqrt2\,g)$. At α < 2, g ≤ 0.5 is at or
below the finite-N threshold, where no N = ∞ theory applies (derivation.md §3.2).

### Top exponent vs network size, up to N = 32k

![top exponent vs N](results/lambda_vs_N.png)

Filled markers: fixed W (two networks per point up to 4k, one network at 8k–32k). Open markers: W redrawn at every
step. Dashed lines: formula [L14].

### What holds

- **Gaussian (α = 2):** the theory matches to the third decimal at every gain, with no N-dependence. This calibrates
  the code and the weight convention.
- **Heavy-tailed activity theory ([L3]):** the predicted typical input size (median |h|) matches the simulations at
  every chaotic gain. For example, α = 1.5: predicted 0.258 / 1.046 / 2.544, simulated 0.254 / 1.039 / 2.469 at
  g = 0.75 / 1.5 / 3 (`comparison.csv`).
- **The one-step growth factor:** two independent checks agree with the formula.
  - Brute-force sum over $10^5$ heavy-tailed inputs: 1.58 ± 0.12 vs 1.66.
  - First step of a random perturbation in the network: log-growth 0.37 vs 0.42.
- **The building block $Q_\theta$** agrees with direct real-space integration to 6 digits.

### What does not

- **For α < 2, the long-run top exponent stays 25–45% below [L14] at every N tried, up to 32k.** It rises with N, by
  roughly 0.005–0.02 per doubling.
- **The extra growth [L14] predicts after the first step is only partly realized.** Formula: 0.86 per step.
  Simulated at N = 16000: about 0.6–0.7 per step from step 2 on (`shorttime_results.jsonl`, α = 1.5, g = 1.5).
  An apparent match at N = 4000 (0.81, 0.89 at steps 3–4) was noise: it did not reproduce at 16000. The α = 1
  lines in that file are measurements only, because the formula's θ = 1 value is infinite at α = 1.
- **Redrawing W every step changes nothing** (α = 1.5, g = 1.5: 0.267 / 0.277 annealed vs 0.263 / 0.278 fixed at
  N = 1k / 2k; α = 1: 0.263 / 0.295 vs 0.272 / 0.300). So the gap is **not** caused by the network reusing the same
  strong couplings over time.

### Working explanation, and a test I recorded in advance

The extra growth in [L14] comes from a rare event: a neuron whose output is near zero at the moment it has an
unusually strong outgoing coupling. Per neuron, these contributions have a tail index of about $(1+\alpha)/2$
(derivation.md §3.6, caveat 3). That is barely above the point where the average stops existing. A network averages
them over only N neurons per step, so it should approach the N = ∞ value very slowly: like
$N^{-(\alpha-1)/(\alpha+1)}$, and only like $1/\ln N$ at α = 1. This would also explain why redrawing W does not help.

Before the N = 32k runs finished, I wrote predictions from this rate, with the constant fixed at one smaller N
(`results/prediction_N32000.md`):

| case | [L14] | predicted (approach to [L14]) | predicted (plain log rise) | **observed N = 32k** |
|---|---|---|---|---|
| α = 1, g = 1.5 | 0.532 | 0.358 | 0.364 | **0.367** |
| α = 1.5, g = 1.5 | 0.421 | 0.342 | 0.338 | **0.320** |
| α = 1.5, g = 0.75 | 0.186 | 0.140 | 0.126 | **0.122** |

- At α = 1 the data keep up with the hypothesis.
- At α = 1.5 they rise more slowly than "approach [L14] at rate $N^{-0.2}$" requires.

So the test is **inconclusive and leans against** [L14] being the large-N limit at α = 1.5. Either the rate estimate
is too optimistic, or the N = ∞ limit itself lies below [L14]. The second would mean the order-of-limits assumption
(step 8 in derivation.md) fails for heavy tails. All points at 8k–32k come from a single network each.

## Bottom line

1. **The heavy-tailed theory's structure is sound where it can be checked.** It is exact at α = 2, the activity part
   is accurate, and the one-step quantities are confirmed.
2. **Do not use [L14] as a prediction for networks of the size you simulate.** For α < 2 it overestimates the top
   exponent by 25–45% at N ≤ 32k, and the gap closes very slowly, if at all.
3. **The finite-N effect itself is the thesis-relevant finding.** In heavy-tailed networks the top exponent keeps
   drifting up with N, about 0.005–0.02 per doubling, where the Gaussian one is flat. Any comparison of λ across
   α at fixed N mixes the α effect with this drift.
4. **Open problems** (derivation.md §3.8):
   - Solve the full $F(s)$ by population dynamics.
   - Settle whether the large-N limit is [L14] (more N, more networks per N).
   - Derive the finite-N correction.
