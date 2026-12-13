# Project journal

*A short history of what this project has done and learned. Updated 2026-12-13.*

Written for whoever picks this up next — including future me, and a PI who wants the arc
without the commit log. For how the repo is organised and how to run anything, see
[CLAUDE.md](../CLAUDE.md). For the detailed literature position, see
[project_review_and_literature_scan_2026-11-30.md](project_review_and_literature_scan_2026-11-30.md).

---

## The question

How does the dimensionality of RNN activity behave near the transition to chaos, and what
of it survives when you only record part of the network?

That last clause is the thesis. A real recording is **driven**, **subsampled** and
**short**, so a measurement that only works at full sampling on an autonomous network is of
no use in vivo. Much of what follows is about which measurements survive those three
constraints — and a surprising amount of it is about which ones do not.

Two landmarks organise everything: `g*_eig = 1/ρ(W₀)`, where the linearization loses
stability, and `g*_MLE`, where the maximal Lyapunov exponent crosses zero. They are not the
same gain. All results are reported in `u = (g − g*_eig)/(g*_MLE − g*_eig)`.

---

## Phases

### Mar–Jun 2026 — the package

`HeavyRNN.jl`: dynamics, weight samplers, recorders, the Lyapunov and participation-ratio
analysis, GPU support. The scientific target was reproducing Xie, Mihalas & Kuśmierz
(NeurIPS 2025) on Lévy α-stable weights, then going past it to the N-dependence of attractor
dimensionality. Ended with a `weights_eigen` sub-project on spectra and the first "big N"
GPU sweeps.

### Oct 2026 — the audit, and the retractions

A systematic re-check of the metrics (`code_fixes.md`: PR-1..4, SVCA-1..5, LYAP-1..5) found
real bugs, and re-measurement overturned four published-internally findings:

| claimed | what it actually was |
|---|---|
| Double zero-crossings of λ rise with heavier tails (230/1350 networks) | unresolved probes forced to vote on a sign; 8/1350 survive |
| Chaos onset located to high precision | λ hugs zero over a wide band, so the precision was false |
| λ(g) is a curve per network | the starting state was being redrawn at every gain |
| D rises steadily below onset | the driven run was measuring the input, not the network |
| PR(N) measured at T = 10 000 | at N ≫ T the recording length caps PR, by up to 4× at N = 32 000 |

**This is the most defensible original contribution currently in the repository**, and it is
already done. Every one of these artefacts would bite anyone measuring dimensionality near
criticality in real data, where the recording is short, the sign of an exponent cannot be
checked, and the state cannot be reset. It deserves a methods chapter, not an appendix.

### Nov 2026 — the two pipelines, and the small studies

**Q2** (now `pipeline/landmarks`) bisects the MLE per network and writes `units.csv`.
**Q1** (now `pipeline/recordings`) builds an 18-rung ladder from each network's own
landmarks and records trajectories.

Headline from Q2: **the gap between the two landmarks is roughly additive, not
multiplicative.** The gap stays near 0.13 in gain units at every α (±13%), while the ratio
spans 1.17–1.96 — because `g*_eig` grows fourfold from α = 1 to α = 2. So the eigenvalue
criterion does not "fail worse" for heavy tails; it sits a roughly fixed distance below
onset, and heavy-tailed networks have a small `g*_eig`.

Headline from Q1: **dimensionality takes off with chaos, not with the eigenvalue
instability.** Autonomous D sits flat at 2.0–2.2 across a 16% span of gain, then climbs two
orders of magnitude past `g*_MLE`.

Nine small studies (`s1`–`s7`, `gain_transition`, `topological_complexity`) settled method
questions. The two that matter most:

- **s6** — under random subsampling, `D(M) = 1/(1/M + 1/D_∞)`. An identity, not a fit. The
  *form* of D(M) cannot differ between regimes; only `D_∞` changes. This closes Q1 as
  originally framed — and makes a parameter-free null model for spatial sampling, which is
  worth more.
- **s7** — N is **not** recoverable from subsets, and PR(N) only if N is already known. At
  N ≫ T, `1/PR_T = 1/PR + 1/T`.

### Dec 2026 — weight families

Three families beyond α-stable, at N = 3025: signed log-normal, and an exponential distance
kernel added to either a Gaussian or a log-normal matrix on a 55×55 torus.

**Signed log-normal turned out to be indistinguishable from Gaussian** — and that is
universality, not a bug. Its entries have kurtosis 46 against 3, but the circular law needs
only iid, zero mean and finite variance, and at σ = 1 the matrix is well inside the
universal regime (N is 63× the kurtosis). The same sampler leaves the disc decisively at
σ ≥ 1.75, which is the control that proves the code is sound. **So σ = 1 does not test what
the family was added to test** — a design finding, not a defect.

The additive spatial kernel is capped at c ≈ 0.05, because its uniform (k = 0) mode
dominates: eigenvalues 303.9, 297.3, 297.3 at λ = 1.

### Dec 2026 — spatial structure at N = 625

Three constructions that each remove one limit of the additive kernel, on a 25×25 torus:
**sparse Dale** (binary, distance-decaying connection probability, 80/20 E/I, exactly
balanced), **DoG** (centre-surround, zero row sum, so no uniform mode), and
**multiplicative** (distance modulates the *variance* of a random connection, so no mean is
added at all).

A spectral gate ran before any sweep and earned its keep twice: it caught that `sparse_dale`
was not holding degree fixed across λ (18.9 → 50.2, because the probability cap was
binding), and that `mult_spatial` has no chaos onset at all at λ = 0.5.

Results: every structured family sits above the Gaussian control (1.246). Multiplicative
reaches **3.26** at λ = 1 — the largest ratio in the project — and converges back to the
Gaussian value as the modulation flattens, which is the limit it should reach.

**But the 3.26 does not mean a wide chaotic window.** That family is already 7.9%
tanh-saturated at its own onset, 88% of its eigenvalues sit inside ρ/2, and its PC
trajectory is still a closed limit cycle holding 98.4% of variance two octaves past
`g*_MLE`. ρ is set by a handful of localized real modes, so the ratio describes those modes
and not the network — exactly the situation Lévy α = 1 is in.

**The ratio is N-dependent even for Gaussian** (1.246 at N = 625 vs 1.147 at N = 3025),
which is why the controls were re-run rather than borrowed.

### The open thread: what sets dimensionality inside the window

Noticed by the user in the driven data and chased down: inside the transition window,
driven networks are **bimodal** — a realization either sits at D ≈ 2 or two orders of
magnitude higher. A median over six realizations crosses between the branches and draws a
rise-then-fall that no individual network does.

The branch is set by **the first eigenvalue of W₀ to cross**:

| crossing | bifurcation | what the state does | driven PR |
|---|---|---|---|
| complex pair | Hopf | limit cycle | ≈ 2 (17/17 realizations, 1.7–6.6) |
| real, positive | pitchfork | **static** fixed point | median 35, up to 478 |
| real, negative | period-doubling | period-2 orbit | ≈ 1–2 |

Confirmed directly: real-leading networks are frozen to machine precision (drift 0.0e+00
over the last 3000 samples), complex-leading ones have drift hundreds of times their own
magnitude. It is driven-only because at a fixed point the autonomous network has no variance
to measure at all — the input is the only thing that exposes the local response.

**Period-doubling is a discrete-map artefact with no continuous-time analogue**, and it is
the source of every exception to the rule. That is the strongest argument yet for changing
the dynamics.

---

## Where it stands, and what is next

**The planned change: continuous time.** Everything so far uses the discrete map
`x_{t+1} = tanh(W·x_t + u)`. `make_leaky_pre_activation` — the Sompolinsky–Crisanti–Sommers
form, which the Clark (2026) Lyapunov theory is written for — already exists in
`dynamics.jl` and is unused. Switching removes period-doubling, removes the tanh saturation
ceiling (the pre-activation variable is unbounded), and changes the instability criterion
from `|λ| > 1/g` to `Re(λ) > 1/g`. When it lands, every discrete-map corpus becomes
`superseded`.

**Three measurement limits to respect**, all established here rather than assumed:

1. **The correlation dimension saturates near 50** at T = 15 000 and tracks truth only to
   about d = 10 — while r² stays above 0.99 throughout. A clean fit is not evidence. PCA
   does not fix it; it makes the estimate track the number of components you kept.
2. **PR ≈ 2 is a limit cycle, not a 2-D attractor.** PR is a second-moment measure and
   over-reads curved manifolds. The disagreement between PR and `d_corr` is the diagnostic.
3. **tanh saturation** is 0% inside the transition window but reaches 17–50% above onset,
   worst for `mult_spatial`. Deep-chaos metrics there count sign configurations, not
   continuous degrees of freedom.

**The thesis's main line** is still spatial sampling: random subsampling yields exactly one
number (s6), so any departure under contiguous-window sampling is spatial information
measured against a null with no free parameters. The literature scan found nobody occupying
that question — Manley scales the recording up but does not vary how it is sampled; Xie
varies the weight statistics but never subsamples; Wilting subsamples but measures a
branching parameter, not dimensionality.

**Infrastructure, 2026-12-13.** The repo went from 583 GB to 1.1 GB and was reorganised into
`packages/` (the simulation package), `research/` (the code that drives it) and `results/`
(everything measured, one directory per corpus). Trajectories are gone — rebuildable
bit-for-bit from the seed, verified to `0.0e+00` — so **a new metric on an old corpus now
requires a re-record**: minutes at N = 625, hours at N = 3025.
