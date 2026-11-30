# RNN Subsampling Thesis — Plan for the Next Phase

2026-11-30 · Gal Ashkenazi
Claude Doc: https://claude.ai/artifact/A5n2jLqrvLHafVK42eJVqC

---

## Where this leaves the thesis

Six results are settled. Five of them are about the model; one is about the method, and it is the
one that decides what the thesis can claim.

| # | Result | What it closes |
| --- | --- | --- |
| 1 | The two critical gains sit a constant distance apart: 0.121–0.157 in gain units at every α, while the ratio spans 1.17–1.88 only because `g*_eig` shrinks fourfold | "The eigenvalue criterion fails worse for heavy tails" is wrong. The offset is additive |
| 2 | Under random subsampling, correlation PR obeys `1/D(M) = 1/M + 1/D_inf` exactly — one number per network, 92.5% of cells within 2% | **D(M) cannot read criticality.** Its shape is fixed; only `D_inf` moves |
| 3 | In autonomous networks the dimensionality jump arrives at chaos onset, not at the linear instability | Dimensionality tracks the Lyapunov transition, not the spectral one |
| 4 | D is flat across the whole interval between `g*_eig` and `g*_MLE` | The interval is dynamically real, not a measurement gap |
| 5 | D(g) has a different shape driven and autonomous — a U-curve under drive, dipping about 200× | In-vivo data is driven, so the driven curve is the relevant one |
| 6 | Covariance PR and correlation PR diverge badly for heavy tails: fitted variance unevenness a = 1.01 at α = 2, 1.54 at 1.5, 2.51 at 1 | The gap between the two is itself a signal, not a nuisance |

**The problem they create together.** Result 2 is the answer to Q1 as it was asked, and it is
negative. Results 1, 3 and 4 are all statements about position on the gain axis, measured with the
Lyapunov exponent — which no experimentalist can compute from a recording. So the thesis currently
has a strong methods chapter, a clean negative headline, and no positive claim an experimentalist
could use.

Results 5 and 6 are the two that are not yet spent. The plan below is about converting them, plus
the scale-dependent measure, into that positive claim.

---

## The spine

The one thing to understand before planning anything: **the scale-dependent PR is a scale in state
space, not a number of neurons.** Recanatesi et al. define it as the PR of the local covariance
inside a ball of radius r, averaged over centres — it goes to the correlation dimension as r → 0 and
to the ordinary global PR at large r. So r and M are independent axes, and the degeneracy proved in
s6 is a statement about M alone.

That gives the thesis a claim it can actually make:

> The shape of D(M) under random subsampling cannot locate criticality, because that shape is fixed
> by a single number. The shape of D(r) at fixed M can, and so can the gap between covariance and
> correlation PR — and both are measurable from a recording.

Four tracks serve it:

| Track | Question | Serves |
| --- | --- | --- |
| A | How does sdPR look across tail indices, and does subsampling collapse it the way it collapses PR? | The spine. If it collapses, the spine dies |
| B | What characterises the transition to chaos per tail, in observables an experimentalist has? | Supplies the quantities A and C are tested against |
| C | Can the covariance-PR / correlation-PR gap estimate the tail index? | A second, independent positive claim |
| D | Spatial model, then in-vivo fitting | Aims 2 and 3, gated on A–C |

**The falsifier, and it should be run first.** If sdPR under random subsampling turns out to obey its
own one-number law — some `D(M, r) = f(M, r, one parameter)` — then the scale axis adds nothing that
the neuron axis did not, the spine collapses, and the thesis falls back to the negative result plus
the methods contribution. That is a survivable outcome but it changes everything downstream, so it is
worth knowing in week one rather than month three. Track A step 2 is designed to answer exactly that.

---

## Track A — sdPR across tail indices

### What it is

```latex
D_{PR}(r) = \frac{1}{T}\sum_i \frac{\left(\mathrm{Tr}\,\Sigma_i(r)\right)^2}{\mathrm{Tr}\left(\Sigma_i(r)^2\right)}
```

where `Σ_i(r)` is the covariance of the points inside a ball of radius r around point i. It equals
the correlation dimension as r → 0 and the ordinary PR at large r (Recanatesi et al., *Patterns*
3:100555, 2022, Eqs. 2.2 and 2.3).

### Why it is the right measure for this project

Xie et al. report that as α falls, the Lyapunov dimension `D_KY` collapses while the PR drops far
less, and they say in as many words that they cannot explain the mismatch — PR is a second-order
statistic over variance, `D_KY` is set by local expansion rates. Those are the two ends of the sdPR
curve. So sdPR does not just add a measurement here, it turns their unexplained gap between two
numbers into a curve with a shape, and the shape is the result.

### The steps, in order

1. **Implement and validate.** Reproduce their Figure 1: sdPR of the Lorenz attractor should be flat
   near 2 across scales, and the noisy 2D spiral should go 2 at small r, down towards 1 in the
   middle, back to 2 at large r. Non-negotiable — an unvalidated sdPR is worth nothing, and the
   spiral is the case that catches sign and normalization errors.
2. **Run the falsifier.** One α, one gain, on existing Q1 v1 trajectories: compute sdPR on random
   subsamples of M neurons across a grid of r, and test whether `D(M, r)` collapses onto a
   one-parameter family the way correlation PR does. This is the cheapest decisive experiment in the
   plan and it comes before any sweep.
3. **Sweep.** sdPR(r) for all 15 α across the gain ladder, autonomous and driven, at a few M. Only
   after step 2 says there is something to sweep.
4. **Map what is reachable.** Record, for each (M, T), the range of r where balls are populated
   enough to trust. That map is itself a deliverable — it says what an experimentalist with M
   neurons and T samples can and cannot see.

### Two implementation notes that decide whether this works

**Never form the M × M local covariance.** With k points in a ball and k < M, centre them into X
(k × M) and use `Tr Σ = ‖X‖_F² / k` and `Tr Σ² = ‖X Xᵀ‖_F² / k²`. The Gram matrix is k × k. Forming
Σ at M = 2000 for every centre is the difference between minutes and days.

**Set r in the data's own units.** Use quantiles of the pairwise-distance distribution, not absolute
radii. Heavy-tailed networks differ from Gaussian ones by orders of magnitude in activity scale, and
an absolute r grid would compare different parts of two curves and call it an α effect.

### The main risk, and the way it turns useful

Ball occupancy. Recanatesi et al. note that with 50,000 points they cannot reach a small-r plateau
even in 10 dimensions; at M = 2000 the small-r end is simply unreachable. The mitigation is the
thesis's own variable: **subsampling to small M is what makes small r reachable.** So the accessible
region of the (M, r) plane is set by the same constraint the thesis studies, and step 4 turns that
limitation into the figure.

### What counts as an answer

A prediction worth trying to kill: because heavy-tailed activity is dominated by a few units, the
local covariance at small r should be far more concentrated than the global one, so **the sdPR curve
should fall more steeply in r as α decreases**, and most steeply near chaos onset. If the steepness
separates α at fixed distance from criticality — and separates distance from criticality at fixed α —
that is the positive claim.

---

## Track B — what characterises the transition, per tail

The useful filter is not "which observables separate α" — many will. It is **which of them an
experimentalist could compute**. Three columns decide that: does it need all N neurons, does it need
the tangent dynamics, does it survive a short recording.

| Observable | Sees | All N? | Tangent? | Status |
| --- | --- | --- | --- | --- |
| λ(g) shape, the dip | Saturation of the unstable mode | yes | yes | Done |
| Lyapunov spectrum, `D_KY` | Local expansion rates | yes | yes | Xie did 3 α at K = 100; ours would be 15 α, N = 2000 |
| Multiscale permutation entropy | Temporal complexity, per unit | **no** | no | `src/analysis/entropy.jl` started |
| Intrinsic timescale / autocorrelation | Critical slowing | no | no | s7 gives the recording-length law already |
| sdPR steepness in r | Local vs global geometry | no | no | Track A |
| covPR / corrPR gap | Variance heterogeneity | no | no | Track C |
| Branching ratio, MR estimator | Propagation near criticality | **no, by design** | no | Not started |

### The two that matter most

**The Lyapunov spectrum is the calibration, not the deliverable.** Nobody can measure it in a brain.
Its job is to be the ground truth against which every row below it is scored: for each candidate
observable, how well does it recover distance-from-criticality and α, given only M neurons and T
samples? That framing turns Track B from a survey into a benchmark, and the benchmark is the thesis
chapter. The existing QR code already extracts the full spectrum, so this is a sweep, not new
machinery.

**The branching ratio is the sharpest comparison available.** Wilting and Priesemann's MR estimator
was designed specifically to be invariant under subsampling — which is exactly the property s6 proved
that PR-based dimensionality lacks. Running both on the same networks across α gives a clean
statement: under random subsampling, dimensionality is degenerate and the branching ratio is not,
*and here is where the branching ratio itself breaks when the weights are heavy-tailed.* That last
clause is the new part, and it is a result whether it breaks or holds.

### On permutation entropy

It is the only row that works on a **single** unit, which makes it the most in-vivo-portable thing on
the list, and the multiscale version adds a time axis that is complementary to sdPR's state-space
axis. Two predictions worth testing early, both cheap on existing trajectories:

1. MPE against gain should mirror the λ(g) shape — an abrupt rise at α = 1, a drift at α = 2. If it
   does, a single neuron's time series carries the sharpness result.
2. The **spread** of MPE across units should widen as α falls, because a few mega-synapse units
   dominate while the rest stay quiet. That makes the across-neuron spread a second tail-index
   readout, independent of Track C's.

### Order

Spectrum sweep first (it is the calibration everything else is scored against), then MPE on existing
trajectories, then the branching ratio. Timescale and autocorrelation come free with the MPE pass
since they read the same time series.

---

## Track C — the covPR / corrPR gap as a tail-index estimator

This is the most ownable idea on the list, because the quantity it needs is almost free.

### The estimator is already written down

s6's two-number form for covariance PR is `D(M) = M / (a + (M−1)b)` with

```latex
a = \frac{\langle v^2\rangle}{\langle v\rangle^2} = 1 + \mathrm{CV}^2(v)
```

over the per-neuron variances v. Correlation PR is the same formula with a fixed at 1 — that *is* the
difference between the two measures. So the gap between covPR and corrPR is not a nuisance to be
normalized away; it **is** a, the squared coefficient of variation of neuronal variances, and s6
already measured it: 1.01 at α = 2, 1.54 at α = 1.5, 2.51 at α = 1.

No fitting, no criticality assumption, no tangent dynamics. Just the variances of however many
neurons you recorded.

### What has to be checked before it is a claim

1. **Does a depend on gain as well as α?** If it moves as much along g as along α it is not an α
   estimator. The a(α, g) surface comes straight out of the existing Q1 v1 metrics — this is the
   first thing to run and it is an afternoon.
2. **How many neurons does a need?** a is a ratio of moments of a heavy-tailed quantity, so **the
   estimator suffers from the same heavy tails it is detecting**: `mean(v²)` converges slowly exactly
   where a is large. Quantify M needed for a given relative error, per α. This caveat is the honest
   heart of the track and it should be in the figure, not a footnote.
3. **How long a recording?** Per-neuron variance converges far faster than PR does, so this is
   probably permissive — but s7's law exists because the intuition failed once already. Check it.
4. **What else could produce a large a?** Firing-rate heterogeneity in real cortex has many causes
   that have nothing to do with synaptic weight tails. The defensible claim is that a large a is
   **necessary, not sufficient**, and the work that earns it is showing which competing mechanisms —
   sparsity, Dale's law, a broad input distribution — produce the same a in the model.

### A validation that costs one sweep

Xie's Appendix K prunes the top 1% of weights and the heavy-tail behaviour disappears. If a is really
reading the mega-synapses, a should collapse towards 1 under that pruning while the bottom-95%
pruning leaves it alone. That is a direct causal test of what the estimator is sensing, and it reuses
their experiment.

### Why it matters beyond the thesis

If this holds, it is a single number, computable from any population recording, that reports how
heavy-tailed the effective coupling is — with no need to know where the system sits relative to
criticality. That is a cleaner external contribution than anything else in the plan, and it is the
part most likely to be used by someone else.

---

## Track D — spatial structure, then in-vivo

### Spatial is not "more realism". It is the condition under which the negative result stops holding

Read the s6 proof again and notice what it assumes: *when the M neurons are drawn at random, every
pair in the sample is a random pair of the whole network, so the sample's mean squared correlation
equals the network's at every M.* That sentence is the whole degeneracy. It is a statement about
**random** sampling.

A real recording is not a random subsample. An electrode array, a two-photon field of view, a
Neuropixels shank — all of them sample a spatially contiguous patch. If connectivity is
distance-dependent, the pairs inside a patch are closer than random pairs, the sample's mean squared
correlation is not the network's, and **D(M) regains a shape that depends on something other than
`D_inf`**.

That makes Track D the rescue path for the original question, not an extension tacked on afterwards.
And the quantity that should control it is the correlation length relative to the patch size — which
diverges near criticality. If that works, subsampling reads criticality after all, through the
geometry rather than through the count.

### The experiment the model exists for

The same network, sampled two ways: M neurons at random, and M neurons contiguous. Paired, identical
weights, identical gain. The difference between the two D(M) curves is the signal, and no
experimentalist can run this comparison — which is exactly why it is worth simulating.

Predictions, in order of how badly they would hurt if false:

1. Contiguous D(M) departs from the hyperbola; random D(M) does not. If both stay on it, spatial
   structure does not rescue the question.
2. The size of the departure grows as the correlation length approaches the patch size.
3. The correlation length grows as the network approaches criticality, so the departure is largest
   near the transition — and the shape of the departure, not its size, is what carries the distance.

### Keep the model minimal

One change from the current model: put the units on a ring or a 2D sheet and make the weight scale
distance-dependent, keeping the same symmetric α-stable draws. One new parameter, the spatial
constant. Resist adding Dale's law, delays, or spiking in the same step — with three new mechanisms
at once, a null result is uninterpretable. Those come after the one-parameter version either works or
does not.

### In-vivo, smallest useful version

Do not start with parameter fitting. Start by computing whichever observable Tracks A–C select, on a
public dataset with known electrode geometry, for random against contiguous subsets of the recorded
population. If the model predicts a specific difference between those two curves and the data shows
it, that is the validation — and it needs no fitted parameters at all. Fitting comes after, and only
for the parameters the chosen observable actually constrains.

---

## Order of work

Everything in the first block runs on data that already exists. None of it needs the cluster, and
together it decides which of the later blocks are worth starting.

| Order | Job | Track | Gated by | Cost |
| --- | --- | --- | --- | --- |
| 1 | a(α, g) surface from Q1 v1 metrics | C | — | an afternoon |
| 2 | sdPR implemented, validated on Lorenz and the noisy spiral | A | — | days |
| 3 | **The falsifier**: does `D(M, r)` collapse to one parameter? | A | 2 | a day once 2 works |
| 4 | MPE against gain, and its spread across units | B | — | days, `entropy.jl` is started |
| 5 | Lyapunov spectrum sweep, 15 α, N = 2000 | B | — | compute, not thought |
| 6 | sdPR sweep across α and gain, driven and autonomous | A | 3 says yes | weeks |
| 7 | M and T needed to estimate a; competing mechanisms | C | 1 | weeks |
| 8 | Spatial model, one parameter, random vs contiguous D(M) | D | — | weeks |
| 9 | Benchmark: which observable recovers criticality from M neurons, T samples | B | 5, and whichever of 6 and 7 survive | the main chapter |
| 10 | In-vivo: the chosen observable, random vs contiguous, no fitting | D | 8, 9 | later |

### Two independent rescue paths, and that is the point

Track A rescues the question through the **state-space scale**: D(r) has a shape where D(M) does not.
Track D rescues it through the **sampling geometry**: contiguous subsamples violate the assumption
the degeneracy proof rests on. They do not depend on each other. If the falsifier at job 3 kills
Track A, Track D is untouched and job 8 still runs — which is why job 8 carries no gate in the table.

### What to cut, for now

- **Extending the sweep below α = 1.** Genuinely interesting, and it belongs to the Xie comparison,
  not to the thesis spine. Park it for the paper.
- **N-scaling, and most of gaps 3–8 in the sharpness report.** Same reason. Gaps 1 and 2 there are
  nearly free and make a strong figure, so do them while writing Q2 up — not before.
- **Any second mechanism in the spatial model.** Dale's law, delays and spiking each get their own
  step, after the one-parameter version has an answer.
- **Fitting in-vivo parameters before an observable is chosen.** Unbounded work with no stopping rule.

### The decision points, written down in advance

1. **After job 1:** is a's movement along gain small compared with its movement along α? If not,
   Track C becomes a joint (α, g) readout rather than a tail estimator, which is a weaker but still
   usable claim.
2. **After job 3:** does the scale axis add anything the neuron axis did not? No means jobs 6 and 9's
   sdPR rows disappear and the plan narrows to B, C and D.
3. **After job 8:** does contiguous sampling break the hyperbola? If neither 3 nor 8 goes the right
   way, the thesis is the degeneracy result plus the benchmark — a clean negative headline with a
   methods contribution underneath it. That is a complete thesis; it is just not the one worth
   betting on first.
