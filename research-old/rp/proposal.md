# Dimensionality Scaling in Heavy-Tailed Recurrent Networks

### From how dimensionality scales with network size, to how it scales with the number of neurons you happen to sample from one

**MSc Thesis Prospectus — Draft**
Gal Ashkenazi · Shriki Lab, Ben-Gurion University · September 2026

---

## Contents

1. [Background & motivation](#1-background--motivation)
2. [Aim 1 — dimensionality vs. network size (largely complete)](#2-aim-1--dimensionality-vs-network-size)
3. [Aim 2 — dimensionality vs. sample size (proposed)](#3-aim-2--dimensionality-vs-sample-size)
4. [Risks & open methodological issues](#4-risks--open-methodological-issues)
5. [Timeline](#5-timeline)
6. [Expected contributions](#6-expected-contributions)
7. [References](#7-references)

---

## 1. Background & motivation

Recurrent networks poised at the *edge of chaos* — the gain at which the maximal Lyapunov exponent crosses zero — are believed to maximize computational capacity, dynamic range, and separation of inputs (Sompolinsky, Crisanti & Sommers, 1988; Bertschinger & Natschläger, 2004). A parallel line of work asks a geometric question about the same transition: how many independent degrees of freedom does the network's activity actually explore? Manley et al. (2024) showed, using a cross-validated dimensionality estimator (SVCA) in primate visual cortex, that population dimensionality grows *without bound* as more neurons are recorded — a result a plain participation-ratio (PR) estimate misses, because PR saturates once a handful of directions dominate the variance.

This thesis works with the model introduced by Xie, Mihalas & Kuśmierz (2025):

$$x_{t+1} = \tanh(W x_t), \qquad W_{ij} \sim S_\alpha\!\left(\frac{g}{N^{1/\alpha}}\right)$$

$\alpha \in (0,2]$ sets the tail weight of the weight distribution: $\alpha=2$ recovers the familiar Gaussian RNN; $\alpha<2$ gives heavier tails — occasional very strong synaptic weights — closer to the heavy-tailed synaptic strength distributions reported in real cortex (sparse, lognormal, or power-law). Each $(N,\alpha)$ pair has a critical gain $g^*(N,\alpha)$ at which the network transitions from a stable fixed point to chaos; all experiments are parameterized by the ratio $g/g^*$, so $g/g^*=1$ denotes the edge of chaos regardless of $N$ or $\alpha$.

Two closely related but distinct questions sit inside this framework. This thesis has already made substantial progress on the first; the second is proposed here as the main contribution going forward.

> **Q1 (Aim 1).** How does the dimensionality of a network's chaotic attractor scale with the network's *actual size* $N$ — and does the scaling exponent peak at the edge of chaos? This is the question posed by Xie et al. and the working hypothesis this project opened with.

> **Q2 (Aim 2 — the proposed focus).** No experimentalist records all $N$ neurons in a circuit; they record $M \ll N$ neurons and ask how measured dimensionality grows with $M$. That is not the same operation as Q1 — Q1 varies the *system*, Q2 varies the *observation*. It is not obvious a priori that the two give the same answer. In the one setting where ground truth is fully known — a simulated network of fixed size — does the dimensionality measured by subsampling $M$ neurons out of it match the dimensionality of an actual, independently-simulated network of size $M$?

**Figure 1 — the mechanism, side by side.**

```
 AIM 1 — vary the network                    AIM 2 — vary the readout
 ─────────────────────────                   ─────────────────────────

  (N=250)  (N=1000)  (N=2000)                     N=2000 (fixed)
    ●●        ●●●●       ●●●●●●              ┌───────────────────┐
   simulate  simulate   simulate              │   ●     ●    ●    │
    │         │           │                   │      ┌╌╌╌╌╌╌┐    │
    ▼         ▼           ▼                   │  ●   ╎ M   ╎  ●  │  ← resample
  measure dimensionality (PR, SVCA, D_KY, …)   │      ╎neurons╎   │    M many times
    │         │           │                   │   ●  └╌╌╌╌╌╌┘    │
    ▼         ▼           ▼                   │        ●     ●   │
    └─────────┴───────────┘                   └─────────┬─────────┘
         D(N) ~ N^β                                      ▼
         (hypothesis)                          measure dimensionality
                                                (same metrics)
                                                          │
                                                          ▼
                                                D(M) saturates
                                                (observed, preliminary)

              └──────────── open question ────────────┘
              does D(M) from Aim 2 equal D(N=M) from Aim 1?
              not yet tested — the core proposed comparison of Aim 2
```

*Aim 1 simulates an independent network at each size and measures its dimensionality. Aim 2 fixes one large network and repeatedly reads out random M-neuron subsets. Whether the two produce the same $D(\cdot)$ is the open question this thesis proposes to test directly.*

---

## 2. Aim 1 — dimensionality vs. network size

*Status: largely complete — sweeps done, closing analysis remains.*

### 2.1 Hypothesis

Fitting $D(N) \approx a N^\beta + c$ per condition, the central prediction is $\beta(g/g^*=1) > \beta(g/g^* \neq 1)$ for every $\alpha$, with the effect modulated by tail weight. Four scalar metrics ($D_{KY}$, PR, PR/N, SVCA-dim) and one distributional one (the density of Lyapunov exponents near zero) were chosen to triangulate the same claim from dynamical, linear, and cross-validated angles.

### 2.2 Method

Each run simulates the discrete-time RNN above for 10,000 steps (1,000-step warmup, 9,000 recorded), computes the full Lyapunov spectrum via the QR method, and derives six metrics: $D_{KY}$ (Kaplan-Yorke), slow-mode count, participation ratio (PR), normalized PR, SVCA reliable dimensionality, and the two-NN intrinsic dimension. All of this runs on `HeavyRNN.jl`, a GPU-capable Julia package built for this project (zero-allocation hot loop, analytical Jacobians paired to each dynamics model, CUDA support via `similar()`-based array typing so the same code runs on CPU and GPU).

### 2.3 Sweeps completed

| Sweep | Grid | Conditions | Status |
|---|---|---|---|
| Demo run | N∈{250…1000} (7, log-uniform) × α∈{1.0,1.25,1.5,1.75,2.0} × g/g\*∈11 values (0.9–1.1) × 5 seeds | 385 | Complete |
| Alpha-fine sweep | same N & g/g\* grid × α∈{1.8,…,1.975} (near-Gaussian resolution) × 5 seeds | 462 | Complete |
| Big-N (GPU) | N up to 3,500 — N=5,000 hits a hard per-kernel CUDA timeout on current hardware (§4) | — | Complete to N=3500 |
| Consolidated archive | N∈{250,…,2000} (10, log-uniform) × α∈{1.75,…,2.0} (8) × 11 g/g\* × 5 seeds | 880 | Complete |

### 2.4 Preliminary results

Across the completed grid, PR rises with $g/g^*$ within the tested window: supercritical conditions ($g/g^* \approx 1.05$–$1.1$) show the largest — and noisiest — PR values across all $\alpha$, while the sub-critical branch ($g/g^* < 0.95$) stays low and comparatively flat regardless of $N$. This is consistent with the qualitative direction of the hypothesis, but the rise looks closer to *monotonic across the window* than to an isolated peak exactly at $g/g^*=1$. That distinction matters and is exactly what the remaining fitting step is designed to resolve: it is possible for raw PR to keep climbing with $g/g^*$ while the *exponent* $\beta$ still peaks at criticality — those are different claims, and only the power-law fit distinguishes them.

A complementary refinement, `near_zero_mass`, quantifies the Lyapunov spectrum's mass around $\lambda=0$ directly via KDE (`slow_conv_mass`, `slow_div_mass`, `slow_mode_ratio`, `th_mass_50`) rather than the coarser binary threshold used for `slow_count`. It reuses the already-saved spectra — no new simulation — and gives a finer-grained probe of how the slow manifold's width and asymmetry move with $g/g^*$ and $\alpha$.

### 2.5 Remaining work to close Aim 1

1. Fit $D(N) \approx a N^\beta + c$ per $(\alpha, g/g^*)$ across all four scalar metrics and extract $\beta(g/g^*,\alpha)$ with bootstrap confidence intervals.
2. Test $\beta(g/g^*=1) > \beta(g/g^* \neq 1)$ per metric with a paired/blocked test across seeds, as scoped in the original research plan.
3. Cross-check against `near_zero_mass`: does slow-mode mass also peak at $g/g^*=1$, independent of the PR-based fit?

---

## 3. Aim 2 — dimensionality vs. sample size

*Status: proposed — this is the main thesis contribution going forward.*

### 3.1 Why this question

Manley et al.'s headline claim — that reliable dimensionality grows unboundedly with population size, $D \propto N^{0.67}$ in mouse cortex — is itself measured by subsampling: they never record every cortical neuron, they record a large field of view and ask how the cross-validated dimension grows as they include more of it. That is Q2, not Q1. Every subsampling-based dimensionality curve in the systems-neuroscience literature is implicitly assuming that Q2 and Q1 give the same exponent. This model is a rare setting where that assumption can actually be checked against ground truth, because the "real" dim($N=M$) is directly available from Aim 1's archive.

### 3.2 Method

A two-phase pipeline in `research/subsampling/`, deliberately separated per the project's simulate/analyze split: `simulate.jl` runs one large network and saves its full trajectory plus Lyapunov spectrum; `subsample.jl` then draws many independent random $M$-neuron subsets from that saved trajectory and computes metrics on each subset, independently of the simulation step — so new metrics or new $M$-grids can be computed later without re-simulating.

### 3.3 Completed sweep — `sweep_july2`

| Parameter | Values |
|---|---|
| Source network size $N$ | 2000 (fixed) |
| $\alpha$ | 1.0, 1.25, 1.5, 1.75, 2.0 |
| $g/g^*$ | 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1 |
| Seeds | 20 |
| Subsample size $M$ | 100–1900, step 100 (19 values) |
| Metrics per (seed, $M$) | PR, PR/M, SVCA explained-variance-at-90% count, SVCA log–log spectral slope & $R^2$ |

13,300 result rows, fully analyzed and plotted.

### 3.4 Preliminary results

At criticality ($g/g^*=1.00$), three consistent patterns hold across all five $\alpha$ values:

- **Raw PR saturates with $M$** rather than growing — normalized PR (PR/$M$) decays close to a $1/M$ law, meaning the raw participation ratio itself levels off well before $M$ reaches the source network's full $N=2000$. Subsampling more neurons out of *this fixed network* does not keep revealing new linear dimensions the way Manley et al. found in real cortex.
- **SVCA dimensionality (90%-threshold count) is roughly $M$-independent** once $M$ is a few hundred — a flat line across the whole $M$ range, for every $\alpha$.
- **The SVCA log–log spectral slope flattens with $M$** toward an $\alpha$-dependent asymptote: heavier tails (lower $\alpha$) settle on a *flatter*, less-concentrated spectrum than the Gaussian case — the opposite ordering from Xie et al.'s $D_{KY}$-vs-$\alpha$ result, and worth reconciling directly rather than treating as a contradiction.

None of this yet says whether subsampling *matches* the real N-scaling from Aim 1 — it only characterizes the subsampling curve's own shape. That comparison is the core of the proposed work.

### 3.5 Proposed work

1. **Core test — subsampled $D(M)$ vs. real $D(N=M)$.** Implement the identity-line comparison scoped in the original plan but not yet built: plot subsampled dim($M$) against the actual dim($N=M$) from the Aim-1 archive, per metric, per $(\alpha, g/g^*)$. Points on the identity line mean subsampling recapitulates true scaling; systematic deviation means it doesn't, and the direction/shape of the deviation is itself the finding.
2. **Generality — multiple source-$N$ values.** `sweep_july2` subsamples from one fixed $N=2000$ network. Repeating at $N=1000$ and $N=3500$ (both already within Aim 1's simulated range) tests whether the subsampling-vs-real-network relationship itself depends on how large the parent network is, or is a fixed distortion.
3. **Power — more seeds.** Heavy-tailed weight draws carry high realization-to-realization variance (Xie et al. report CV($g^*$)$\approx 0.3$–$0.5$); 5 seeds is flagged in the project's own working notes as too few for robust conclusions at low $\alpha$. Extending toward 20+ seeds, especially at $\alpha \in \{1.0, 1.25\}$, is a prerequisite for the statistical test in step 5.
4. **Consistency — reconcile the metric batteries.** Aim 1 reports six metrics including $D_{KY}$ and two-NN; the current subsampling pipeline reports PR and the SVCA spectrum only (Lyapunov-spectrum-based metrics don't subsample per-neuron the same way and need a defined proxy — see the top-$M$-exponents approach in the original subsampling plan). Bringing the two batteries into alignment is needed before Aim 1 and Aim 2 numbers can be compared metric-for-metric in step 1.
5. **Statistics — formal test of the matching hypothesis.** Once step 1's comparison exists across seeds, test deviation-from-identity formally per $(\alpha, g/g^*)$ rather than reading it off a scatter plot by eye.

---

## 4. Risks & open methodological issues

Three concrete issues surfaced during the work so far, in order of how directly they threaten the headline claims.

| Issue | Why it matters | Status |
|---|---|---|
| **$g^*$ calibration, $\alpha<2$** | Empirical eigenvalue spectra of $W$ in the complex plane (`research/weights_eigen`) look visibly condensed toward the center for $\alpha<2$ at the nominal $g/g^*=1$, unlike the clean unit-circle ring the Gaussian case shows. This suggests Xie et al.'s analytical $g^*$ (Eq. 7) may be systematically off for heavy tails — which would mean every "$g/g^*=1$" heavy-tailed condition in *both* Aim 1 and Aim 2 is not quite where it claims to be. An empirical correction (spectral-radius / eigenvalue-crossing based) is in progress but unresolved. | **Open** — resolve before over-interpreting $\alpha<2$ criticality claims |
| **Seed count** | 5 seeds (Aim 1 sweeps) is likely too few given the heavy-tailed variance in $g^*$; already flagged in the project's own notes as needing expansion "later on." | Planned increase (§3.5, step 3) |
| **Compute ceiling** | $N=5000$ fails reliably with a CUDA per-kernel-launch timeout on the current GPU (RTX 5080, also driving the desktop) — not a memory issue, a hardware/driver watchdog. $N \leq 3500$ is the practical ceiling for full-spectrum work on this machine. | Accepted constraint — $N \leq 3500$ for new full-spectrum runs |

---

## 5. Timeline

*Relative phasing from the prospectus date — to be calendar-aligned with committee milestones.*

| Phase | Focus |
|---|---|
| Months 1–2 | **Close Aim 1.** Power-law fits, $\beta(g/g^*,\alpha)$ statistical test, near-zero-mass cross-check. In parallel: resolve the $g^*$ calibration issue for $\alpha<2$. |
| Months 2–4 | **Aim 2 core comparison.** Implement subsampled-vs-real $D(M)$ comparison at $N=2000$; reconcile metric batteries between the two pipelines. |
| Months 4–6 | **Generalize & test.** Repeat at additional source-$N$ values; expand seed counts; run the formal matching-hypothesis test per $(\alpha, g/g^*)$. |
| Months 6–8 | **Write-up.** Thesis chapters, figures, defense preparation. |

---

## 6. Expected contributions

- A characterization of dimensionality scaling with network size across the $\alpha$-stable weight family near the edge of chaos, extending Xie et al.'s single-$D_{KY}$ picture to a five-metric, multi-$\alpha$ scaling-exponent map.
- The first direct test — not attempted in any of the five core papers reviewed for this project — of whether neuron-subsampling recovers the true network-scale dimensionality law in a theoretically tractable heavy-tailed RNN. A negative result (subsampling systematically under- or over-estimates true scaling) would directly inform how subsampling-based dimensionality measurements in real recordings, including Manley et al.'s own method, should be interpreted.
- A validated, reusable, GPU-capable simulation package (`HeavyRNN.jl`) for the Shriki Lab's future work on criticality and dimensionality.

---

## 7. References

- Xie, Mihalas & Kuśmierz (2025). *Slow Transition to Low-Dimensional Chaos in Heavy-Tailed RNNs.* NeurIPS.
- Manley, Demas, Kim, Martínez Traub & Vaziri (2024). *Unbounded scaling of dimensionality with neuron number.* bioRxiv.
- Sherf et al. (2025). *From Chaos to Coherence: How Input Drives Dynamic Regimes in RNNs.*
- Facco, d'Errico, Rodriguez & Laio (2017). *Estimating the intrinsic dimension of datasets by a minimal neighborhood information.* Sci. Rep.
- Stringer et al. (2019). *High-dimensional geometry of population responses in visual cortex.* Nature.
- Sompolinsky, Crisanti & Sommers (1988). *Chaos in Random Neural Networks.* Phys. Rev. Lett.
- Bertschinger & Natschläger (2004). *Real-Time Computation at the Edge of Chaos in RNNs.* Neural Computation.
- Chambers, Mallows & Stuck (1976). *A Method for Simulating Stable Random Variables.* JASA. (CMS sampling algorithm.)

---

*Draft prospectus — Shriki Lab, Ben-Gurion University. Prepared from the project's own simulation outputs; see `process_summary.md` in this folder for the full source list and verification notes behind every claim above.*
