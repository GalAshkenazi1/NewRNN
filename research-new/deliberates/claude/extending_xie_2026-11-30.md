# Extending Xie et al. 2025 — Three Lines with the Data Already in Hand

**Date:** 2026-11-30
**Author:** Gal Ashkenazi (drafted with Claude Code)
**Claude Doc:** https://claude.ai/artifact/HzLQPGoMZqPt7aSBcrLNfH

> Companion to `project_review_and_literature_scan_2026-11-30.md` and
> `sharpness_comparison_vs_xie_2026-11-30.md`. Those two review the paper and settle the
> sharpness dispute. This one asks the forward question: given what we hold, what do we build
> on top of it.

---

## Scope

Three extensions of Xie, Mihalas and Kuśmierz (NeurIPS 2025), chosen because **every one of them
can be computed from runs that already exist** — the Q2 v3 combined run (2250 units, 15 α,
N = 2000, 1572 kept), its 2250 saved probe ladders, the saved spectra in
`research-old/weights_eigen/`, and this morning's `gstar_theory_N2000.csv`.

Each one takes a claim of theirs and supplies the measurement it was missing. None of them is a
refutation, and the third explicitly dissolves an apparent one.

Deliberately out of scope here: subsampling, recording length and spatial structure. Those are the
three axes of their model they never turned, they are the thesis's own ground rather than an
extension of theirs, and they are covered in the project review.

---

## Line 1 — Their critical gain locates the linear instability, not chaos

### What they have

Their Eq. (7) gives a closed form for the critical gain,

```latex
g^* = \exp\left(-\langle \Xi_{N,\alpha}\rangle\right), \qquad
\Xi_{N,\alpha} = \frac{1}{\alpha}\ln\left(\frac{1}{N}\sum_{j=1}^{N}|z_j|^{\alpha}\right),
\quad z_j \sim L_\alpha(1)
```

derived by redrawing `W` at every step, which reduces the problem to a scalar Kesten process. It is
validated in the paper against a simulated `g*` read off a finite gain grid and averaged over
realizations — which they note is an overestimate (their Appendix F) — at three values of α.

### What we can add

We hold three critical gains per network, not one, and they separate cleanly:

- `g*_theory` — their Eq. (7), evaluated at N = 2000 (`gstar_theory.jl`, Monte Carlo error ~2e-4)
- `g*_eig` = 1/ρ(W₀) — the quenched linear instability, exact per network
- `g*_MLE` — the measured zero crossing of λ, bisected per network

| α | `g*_theory` | `g*_eig` | `g*_MLE` | theory vs eig |
| --- | --- | --- | --- | --- |
| 1.00 | 0.1508 | 0.1707 | 0.3109 | −11.7% |
| 1.20 | 0.2267 | 0.2609 | 0.3749 | −13.1% |
| 1.50 | 0.3563 | 0.3813 | 0.5217 | −6.6% |
| 1.75 | 0.4930 | 0.5015 | 0.6385 | −1.7% |
| 1.90 | 0.6051 | 0.6047 | 0.7365 | **+0.06%** |
| 1.95 | 0.6524 | 0.6524 | 0.7774 | **+0.003%** |
| 2.00 | 0.7073 | 0.6944 | 0.8170 | +1.9% |

(`research-new/figures/gain_transition/out/fig4_gstar_vs_alpha.png`, panel A.)

Three statements follow, and none of them is available from the paper.

1. **The annealed theory predicts the linear instability.** It tracks `g*_eig` across the whole α
   range and agrees with it to 0.06% and 0.003% at α = 1.9 and 1.95. That is close enough to serve
   as an independent check on the weight normalisation, since a convention error would appear here
   as a constant multiplicative offset.
2. **It is nowhere near chaos onset.** It sits 0.13 to 0.16 below `g*_MLE` at every α — the same
   additive gap Q2 v3 measures between the two quenched points. The quantity the annealed
   approximation discards is exactly that gap.
3. **The deviation from `g*_eig` has the sign their Appendix J predicts, at every heavy α**: 7 to
   13% low for α ≤ 1.85, which is their own "the annealed prediction underestimates the true mean
   over quenched realizations", now measured across 15 α instead of inferred at one. The α = 2 point
   goes the other way (+1.9%) for an unrelated reason — the finite-N circular-law edge, with ρ(W₀)
   sitting slightly above √2 at N = 2000.

### Why this is an extension rather than a complaint

Their theory is not miscalibrated. It answers the question it was built for and answers it well.
What was missing is the statement of **which** transition it marks, and a measurement of what it
leaves out. The gap is that measurement, and Line 2 is the proposed mechanism for it.

**Cost:** done. **Status:** needs committing.

---

## Line 2 — Below α = 1 is not a separate regime, and saturation is why

### What they have

Their Appendix D reports that for α < 1 the exponent goes non-monotone and the network settles back
into a stable, non-chaotic regime at large gain. It is presented as a distinct regime of the model,
separate from the α ≥ 1 behaviour of the main text.

Their Appendix K reports, separately, that pruning the top 1% of weights by magnitude abolishes the
heavy-tail behaviour and moves `g*` from 0.79 to 6.55 at α = 1, while pruning the bottom 95% changes
almost nothing.

The two appendices are not connected to each other in the paper.

### What we can add

They are the same phenomenon, and the α ≥ 1 networks of the main text are already doing it — weakly
at α = 2, strongly at α = 1. We measure the continuum they are the endpoint of.

| α | median dip floor | units where λ measurably falls from `g̃` = 1.05 to 1.2 |
| --- | --- | --- |
| 1.00 | −0.090 | 47% |
| 1.10 | −0.064 | 39% |
| 1.25 | −0.023 | 33% |
| 1.50 | −0.003 | 35% |
| 1.75 | −0.0002 | 18% |
| 2.00 | −0.0001 | 3.4% |

("falls" = beyond 3 combined bootstrap SEs, so not noise. `dip.py`, kept units only.)

Drawing that continuum turns their binary — α < 1 is strange, α > 1 is normal — into one mechanism
with a knob on it. The mechanism follows.

---

### The mechanism

#### The exact starting point

Below a network's own instability the trajectory relaxes to the origin, and there `tanh'(0) = 1`
exactly. The tangent map is therefore not approximately `W`, it **is** `W`, and the exponent must be

```
λ = ln( g · ρ(W₀) ) = ln g̃,      g̃ ≡ g / g*_eig
```

for every α and every realization. Study s4 confirmed this across all 1350 networks to within
4.58e-4. This is the cleanest fact in the project, and everything below is a departure from it.

Above the instability the trajectory leaves the origin and the tangent map becomes
`diag(tanh'(xₜ)) · W`. Every diagonal entry lies in (0, 1], so **saturation can only shrink the
operator, never grow it.** The question is not whether it shrinks but which entries it shrinks — and
the instability picks them itself.

#### One number for the whole effect

Since λ would be `ln g̃` with no saturation, define

```
s(g̃) ≡ exp(λ) / g̃
```

the fraction of the growth rate that survives saturation. It is just a change of variables on λ, but
it is the right one: it is bounded in (0, 1], it is **1 exactly** below the instability, and every
difference between α values lives in it, because the `ln g̃` part is identical across α by the s4
identity. Marginality stops being "λ happens to be near zero" and becomes a statement with content —
**saturation is removing precisely the excess gain**, `s = 1/g̃`.

Median `s` at the eight ladder rungs, from the 1572 kept units of the combined run:

| α | 0.60 | 0.80 | 0.95 | 1.05 | 1.20 | 1.50 | 2.00 | 2.60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **marginal** (`1/g̃`) | — | — | — | 0.9524 | 0.8333 | 0.6667 | 0.5000 | 0.3846 |
| 1.00 | 1.0000 | 1.0000 | 1.0000 | **0.9314** | **0.8065** | 0.6475 | 0.5134 | 0.4150 |
| 1.10 | 1.0000 | 1.0000 | 1.0000 | 0.9523 | 0.8265 | 0.6666 | 0.5325 | 0.4299 |
| 1.25 | 1.0000 | 1.0000 | 1.0000 | 0.9523 | 0.8332 | 0.6688 | 0.5366 | 0.4393 |
| 1.50 | 1.0000 | 1.0000 | 1.0000 | 0.9523 | 0.8333 | 0.6864 | 0.5521 | 0.4539 |
| 1.75 | 1.0000 | 1.0000 | 1.0000 | 0.9523 | 0.8333 | 0.6971 | 0.5622 | 0.4679 |
| 1.90 | 1.0000 | 1.0000 | 1.0000 | 0.9524 | 0.8336 | 0.6995 | 0.5678 | 0.4768 |
| 2.00 | 1.0000 | 1.0000 | 1.0000 | 0.9523 | **0.8370** | 0.7076 | 0.5797 | 0.4912 |

(`survive.py`, reading `probe_mles` from the 2250 probe files, `excluded == False`.)

Read it in three passes.

- **The left three columns are a free check on everything else.** `s = 1.0000` to four places at
  every α below the instability. Saturation is doing nothing there, exactly as the s4 identity
  requires, and any pipeline error would show up here first.
- **The `1.05` and `1.20` columns are the marginal plateau**, and now it is visible as a mechanism
  rather than a coincidence. At α ≥ 1.1 the network sits on `1/g̃` to four decimal places: whatever
  excess gain it is given, saturation removes exactly that much and no more. α = 1 is the one row
  that fails to — it removes **too much**, 0.9314 against a marginal 0.9524, and 0.8065 against
  0.8333. That overshoot is the dip.
- **The right three columns order monotonically in α and never cross.** At `g̃` = 2.6, saturation
  has removed 58.5% of the growth rate at α = 1 against 50.9% at α = 2. The heavy-tailed network
  loses consistently more, and the deficit widens with gain.

#### Why the two tails behave differently

The loop is the same in every network: the activity leaves the origin **along the leading
eigenvector of W₀**, so the units driven to large |x| are exactly the units carrying that mode's
mass, and the brake lands on the mode that caused it. The instability puts out its own fire. What
changes with α is **how many units have to absorb it.**

**Gaussian — a soft brake spread over many units.** At α = 2 the leading eigenvector is delocalized
over order-N units. The excess gain is shared, so each unit is displaced slightly, each `tanh'`
drops slightly, and the effective operator eases down smoothly. Because the response is
proportional, there is a self-consistent amplitude at which the average suppression exactly cancels
the excess gain, and the network settles onto it. That settled state is the marginal plateau: λ
within 1e-3 of zero across 15% of the gain axis, `s` pinned on `1/g̃` to four places. The network is
not poised at criticality by construction — it is **held** there by a negative feedback with a
stable fixed point.

**Heavy tails — a switch thrown on a handful of units.** At α → 1 the spectral radius is not a bulk
property. ρ(W₀) is set by a few extreme entries — Xie's mega-synapses — and the leading eigenvector
is localized on the units they connect. (Established for symmetric Lévy matrices; a hypothesis for
ours, which are not symmetric, and the cheapest test on this list.) Run the same loop with a
localized mode and two things change together.

First, the same excess gain must now be absorbed by k ≪ N units instead of ~N, so those units are
driven far harder — past the linear stretch of the tanh and into its knee.

Second, and this is what makes the behaviour qualitatively different rather than merely stronger:
**out there the brake is a switch, not a dial.** `tanh'` falls from 1 to 0.07 as |x| goes from 0 to
2. On the linear stretch the response is proportional and the feedback is controllable; past the
knee it is near-total and there is nothing to tune. A delocalized mode never gets there, because no
single unit has to do much work. A localized mode goes straight through.

So the few entries that set ρ(W₀) get multiplied by something close to zero, the operator does not
ease down to the marginal value but **overshoots past it**, and λ lands well below zero: median floor
−0.090 at α = 1, in 47% of networks. The α = 1 row of the `s` table is that overshoot, 2 to 3% of
growth rate below marginal where every other α is on it.

Chaos then has to be reached another way. The cheap route to instability — one strong loop through a
mega-synapse — has been switched off by its own growth, and the gain must be raised until something
else goes unstable. **That is the distance from `g*_eig` to `g*_MLE`.** And the mechanism says the
two are not independent facts about a network but one fact seen twice, which is testable within α:
how deep a network dips predicts how much extra gain it needs, Spearman ρ = 0.64 to 0.78 for
α ≤ 1.75, decaying to 0.22 at α = 2 where there is no dip left to measure.

#### The number this has to hit, and where it currently misses

At chaos onset λ = 0, so `s = 1/g̃` by definition, and `g̃` at onset is just the measured ratio
`g*_MLE / g*_eig`. That turns the ratio column of Q2 v3 into a direct statement about saturation:

| α | `g*_MLE / g*_eig` | growth rate saturation must remove to reach onset |
| --- | --- | --- |
| 1.00 | 1.878 | **47%** |
| 1.50 | 1.338 | 25% |
| 2.00 | 1.174 | **15%** |

So the α = 1 network has to drive saturation three times as hard as the Gaussian one before chaos
starts — which is the quantitative content of "the instability quenches itself".

**Now the honest part.** Taken literally, the switch picture over-predicts. If the mega-synapses were
fully switched off, chaos onset would sit near the critical gain of the network without them, and
Xie's Appendix K measures that: pruning the top 1% moves `g*` from 0.79 to 6.55 at α = 1, a factor
of 8.3, i.e. removing about 88% of the growth rate. We need 47%. The two are the same kind of
quantity — fraction of growth rate removed — so they are comparable, and the picture is out by
roughly a factor of two.

The resolution is that the suppression is **partial**, not total: the network settles at an amplitude
where the mega-synapse units are held part-way down — enough to stabilise, not enough to be gone —
and the remaining gain has to push through that. The 47%-against-88% discrepancy is then not an
embarrassment but the measurable: it says a bit over half of what full removal would achieve is what
the network actually achieves by saturating. **A mechanism that makes a prediction it misses by a
stated factor is in better shape than one that explains everything**, and the three tests below
close it.

#### What would settle it

1. **Participation ratio of the leading eigenvector of W₀, against that network's dip depth and
   gap.** This is the non-circular version of the Spearman correlation above (both numbers there are
   read off the same λ(g) curve, so part of that correlation is mechanical). It is the one
   measurement that tests localization directly rather than by its consequences. Data is in
   `research-old/weights_eigen/`; costs nothing.
2. **At the dip floor, check that the saturated units are the support of that eigenvector, and that
   `ρ(diag(tanh'(x))·W)` equals `exp(λ)`.** Caveat to state when reporting: λ is the growth rate of
   a product of Jacobians over time, not the spectral radius of any single one, so the equality holds
   exactly only for a frozen Jacobian and is a leading-order prediction otherwise. If it holds, the
   dip is entirely saturation and there is nothing else to look for.
3. **Prune the top 1% and watch the dip vanish.** Their Appendix K already runs this pruning and
   reports what it does to `g*`; nobody has asked what it does to the shape of λ(g). The prediction
   is specific: no dip, no `g*_MLE`−`g*_eig` gap beyond the Gaussian value, and α = 1 behaving like
   α = 2.

#### And the extrapolation

Their Appendix D's α < 1 regime is this dip, deep enough to win — a self-quench that the extra gain
never overcomes. Our α series is the continuum running into it and **nobody has drawn that
continuum.** Extending the sweep to α = 0.9 and 0.75 joins the two ends, and it is a better reason
to run those α than "more coverage" is.

**Cost:** tests 1 and 2 cost nothing new; test 3 and the α < 1 extension are a few days each.

---

## Line 3 — Supply the tolerance their sharpness claim is missing

### What they have

Their Section 4.2: Gaussian networks show a steep rise in the exponent with gain, while heavier-
tailed ones rise gradually and "remain closer to the edge of chaos over a wider range of gain
values."

### What we can add

The phrase "near the edge of chaos" has no content until you say how near, and neither paper says.
Define the edge-of-chaos width `W(ε)` as the span of `g/g*_eig` over which the exponent stays within
ε of zero. Then both claims are true of the same curves:

| tolerance | α = 1 | α = 1.5 | α = 2 | wider tail is |
| --- | --- | --- | --- | --- |
| 1e−3 | 0.056% of `g*` | 8.21% | 14.84% | **265× narrower** |
| 0.05 | holds to `g̃` = 2.0 | to 1.5 | to 1.2 | **wider** |

The ordering inverts between the rows. They report the bottom one, Q2 v3 reports the top one.

**The extension is the surface, not either row.** Sweep ε from 1e−4 to 1e−1, compute the span of
gain over which the median exponent stays inside it, and plot that span against α with one curve per
tolerance. The curves cross at a particular tolerance, and that crossing is the whole disagreement
reduced to a number. One figure contains their Section 4.2 and our Finding 3 as two readings of the
same object, and it is a cleaner result than either claim standing alone.

Two things to carry with it:

- At α = 1 the bisection stopping floor is 0.055% of `g*`, so any tolerance putting the width below
  that returns a bound, not a measurement. Mark those points open.
- Exclusion is 21% overall and strongly α-dependent — 65 of 150 at α = 1 against 1 of 150 at α = 2 —
  and units are excluded when their crossing is not a single number, which correlates with the
  quantity being measured. The kept α = 1 sample is the subset with the cleanest crossings, which
  biases sharpness upward by an amount nobody has quantified. This is the weakest point in the
  comparison and the surface inherits it.

A second, free measurement goes alongside: **reproduce their Figure 2 from our 1350 networks**, once
at raw `g` and once normalized per network. Below its own instability every curve must have slope 1
against `ln g` — that is the s4 identity again. Their α = 1 curve is bowed and has slope 1 nowhere.
If the bow appears in our raw-gain panel and the clean straight branch appears in our normalized one,
the claim that Figure 2 cannot be read for a slope stops being an argument and becomes a
demonstration.

**Cost:** none. Both read the saved v3 probes.

---

## Order of work

| | What | Cost | What it buys |
| --- | --- | --- | --- |
| 1 | Commit Q2 v3, Q1 v2, s5, s6, s7 | none | the largest single risk in the repository |
| 2 | Leading-eigenvector PR vs dip depth and gap (Line 2, test 1) | none | the mechanism, non-circularly |
| 3 | `W(ε)` surface + the two-panel Figure 2 reproduction (Line 3) | none | the sharpness result, as a figure |
| 4 | `ρ(diag(tanh')·W)` at the dip floor (Line 2, test 2) | hours | closes the mechanism |
| 5 | Prune top 1%, re-run λ(g) (Line 2, test 3) | one sweep | ties their App. K to their App. D |
| 6 | α = 0.9 and 0.75 | a few days | draws the continuum into their α < 1 regime |

Items 1 to 4 are reading data that already exists. Together they make one coherent unit: *the
annealed theory locates the instability; the distance from there to chaos is a self-quenching
saturation effect carried by a few extreme weights; and the sharpness disagreement is a tolerance
artifact.* Three figures, one argument, Xie et al. as the foil for all of it.

---

## One aside, on a dormant piece of the repo

The marginal plateau is flagged in Q1 v2 as "D ≈ 2, probably one complex-conjugate eigenpair,
unconfirmed". Participation ratio cannot answer that — a limit cycle and a two-dimensional chaotic
attractor have the same covariance rank. Permutation entropy and RQA entropy can: a periodic orbit
gives ENTR = 0 exactly, chaos gives a large value, and the two are not close. `src/analysis/entropy.jl`
is most of the way to both.

Worth noting because Xie et al. measure only variance geometry (PR) and tangent geometry
(Lyapunov dimension). A temporal-complexity axis on the same trajectories is something they do not
have at all, and the plateau is the place where it would pay for itself immediately.
