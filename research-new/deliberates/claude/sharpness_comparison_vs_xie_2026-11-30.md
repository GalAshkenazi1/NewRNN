# Sharpness of the Chaos Transition — Our Q2 v3 vs Xie et al. 2025

2026-11-30 · Gal Ashkenazi
Claude Doc: https://claude.ai/artifact/DHHeFV7SxczkVoWmhPoD2V

> Supersedes section 2 of `project_review_and_literature_scan_2026-11-30.md`, which read
> Xie's Section 4.2 as a conflict we could win. It is not a conflict.

---

## Scope

The two results do not contradict each other. They measure sharpness at two different resolutions
on the gain axis, and our own data reproduces both — which means the disagreement is mostly about
what "sharp" means, plus one real measurement artifact on their side.

This report compares one claim only: **does the order-to-chaos transition get sharper or more
gradual as the tails get heavier?**

- **Our side**: the Q2 v3 run (`q2v3_20261118T162235`, 1350 networks, N = 2000,
  α ∈ {1, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2}, 150 realizations each) and study s4, which
  re-reads that run's 1350 saved probe ladders without new simulation.
- **Their side**: Xie, Mihalas and Kuśmierz, *Slow transition to low-dimensional chaos in
  heavy-tailed recurrent neural networks*, NeurIPS 2025, read in full including appendices. The
  claim lives in Section 4.2 and Figure 2; Appendices F, I and J carry the method details that matter.

Left out: where the critical gain sits (a separate disagreement, covered in the project review),
dimensionality, and subsampling. Their paper does not subsample at all, so Aims 1 and 2 are
untouched by it.

---

## The two claims, as each side actually states them

**Xie et al., Section 4.2 (verbatim):** "In networks with Gaussian connectivity (α = 2.0), the
maximal Lyapunov exponent (MLE) increases steeply with gain g, indicating a rapid onset of chaos.
In contrast, RNNs with heavier-tailed weights (lower α) exhibit a slower rise in the MLE as g
increases near the transition (when the MLE is near zero). This gradual transition implies that
these networks remain closer to the edge of chaos over a wider range of gain values."

**Ours, Q2 v3 Finding 3 and s4:** the local slope at the zero crossing is 40.17 at α = 1 against
0.060 at α = 2, a factor of 669; and the marginal window where the exponent sits within 1e-3 of
zero is 0.056% of the critical gain at α = 1 against 14.84% at α = 2.

The two sentences sound like opposites. They are not measurements of the same thing:

| | Xie et al., Figure 2 | Q2 v3 + s4 |
| --- | --- | --- |
| Quantity | mean MLE across 10 trials | per-network MLE, median across networks |
| Gain axis | raw `g`, not normalized | `g/g*_eig`, each network by its own instability |
| Accumulation | last K = 100 of T = 3000 steps | 5000 steps, with a bootstrap SE per point |
| Resolution near onset | a fixed gain grid, read by eye | bisection to 0.055% of `g*_eig` |
| "Near zero" means | small on an axis spanning −4 to +1 | within 1e-3, about 3.6σ at α = 2 |
| Networks | 10 trials × 3 α × 3 sizes | 1350 networks, 9 α, N = 2000 |
| What is compared | the slope over a broad span of `g` | the slope inside the crossing bracket |

So one is a statement about the **macroscopic shape** of the curve over the whole gain axis, and
the other is about the **microscopic crossing**. Both can be true of the same curve, and in our
data both are.

---

## Our own data confirms their claim

Heavy-tailed networks do rise more slowly, and normalizing the gain axis per network does not
remove the effect.

Median maximal Lyapunov exponent at the eight probe gains of the Q2 v3 ladder, kept units only,
with gain expressed as `g/g*_eig` so that every network contributes at the same point:

| α | n | 0.60 | 0.80 | 0.95 | 1.05 | 1.20 | 1.50 | 2.00 | 2.60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.00 | 85 | −0.5108 | −0.2231 | −0.0513 | −0.0223 | −0.0327 | −0.0292 | +0.0265 | +0.0761 |
| 1.25 | 78 | −0.5108 | −0.2231 | −0.0513 | −0.0001 | −0.0002 | +0.0032 | +0.0706 | +0.1330 |
| 1.50 | 95 | −0.5108 | −0.2231 | −0.0513 | −0.0000 | −0.0001 | +0.0292 | +0.0991 | +0.1656 |
| 1.75 | 125 | −0.5108 | −0.2231 | −0.0513 | −0.0000 | −0.0000 | +0.0446 | +0.1172 | +0.1959 |
| 1.80 | 125 | −0.5108 | −0.2231 | −0.0513 | −0.0000 | +0.0001 | +0.0431 | +0.1174 | +0.1996 |
| 1.85 | 131 | −0.5108 | −0.2231 | −0.0513 | −0.0000 | +0.0001 | +0.0498 | +0.1253 | +0.2110 |
| 1.90 | 138 | −0.5108 | −0.2231 | −0.0513 | −0.0000 | +0.0003 | +0.0481 | +0.1271 | +0.2148 |
| 1.95 | 141 | −0.5108 | −0.2231 | −0.0513 | −0.0000 | +0.0015 | +0.0548 | +0.1397 | +0.2333 |
| 2.00 | 149 | −0.5109 | −0.2232 | −0.0513 | −0.0001 | +0.0044 | +0.0596 | +0.1480 | +0.2446 |

(`scratchpad/ladder_lambda.py`, reading `probe_mles` / `probe_gains` from the 1350 probe files,
restricted to units with `excluded == False`.)

Three things follow.

1. **Above the instability the heavy-tailed exponent is lower at every gain, and rises more
   slowly.** At `g/g*_eig` = 1.5 the α = 1 median is still negative, −0.029, while the Gaussian
   median is already +0.060. At 2.6 the gap is 0.076 against 0.245. The ordering is monotone in α
   at every column, with no crossings.
2. **It is not the raw-gain axis doing it.** Every number above is at matched `g/g*_eig`, so
   realization scatter in the transition location is divided out. Their effect survives the control
   we would have used to challenge it.
3. **The α = 1 curve is non-monotone**: −0.0223 at 1.05, then down to −0.0327 at 1.20, then −0.0292
   at 1.50. A shallow dip below zero before the crossing. Xie report exactly this shape for α < 1
   (their Appendix D, noted on p. 6); we see a weak version of it already at α = 1, which is a point
   of contact rather than a disagreement.

The same fact is in s4's chord slopes. In every ladder interval above the instability,
`dλ/d ln(g/g*_eig)` is smaller at α = 1 than at α = 2: −0.002 against 0.040 over 1.05→1.20, 0.045
against 0.244 over 1.20→1.50, 0.215 against 0.308 over 1.50→2.00.

---

## And it confirms ours too, because "near zero" is a tolerance nobody states

The 669× result is also true, from the same curves. The two claims do not collide because the
phrase "remains near the edge of chaos" is only defined once you say how near, and the two sides
use tolerances three orders of magnitude apart.

Define the edge-of-chaos width `W(ε)` as the span of `g/g*_eig` over which the exponent stays
within ε of zero. Then:

| tolerance | instrument | α = 1 | α = 1.5 | α = 2 | wider tail is |
| --- | --- | --- | --- | --- | --- |
| 1e−3 | v3 bisection bracket | 0.056% of `g*` | 8.21% | 14.84% | **265× narrower** |
| 0.05 | ladder medians | holds to `g/g*_eig` = 2.0 | to 1.5 | to 1.2 | **wider** |

The ordering inverts between the two rows. Xie report the bottom row, we report the top one, and
neither paper states its ε.

**Why it inverts.** At α = 2 the exponent is zero to four decimal places from `g/g*_eig` = 1.05 to
1.20: the network is genuinely marginal, and v3's threshold of 1e-3 is 3.6σ there. At α = 1 the
exponent over the same stretch is about −0.03. That is small on an axis running to −4, but our
median bootstrap SE at α = 1 is 1.8e-3, so −0.0327 is roughly 18 standard errors below zero. The
network is not near anything; it is decisively stable, and then it jumps. A tolerance of 0.05
counts that as "at the edge".

So the honest statement, which is stronger than either paper's, is: **heavy-tailed networks hold a
small negative exponent across a much wider range of gain, and then cross abruptly; Gaussian
networks reach an exponent indistinguishable from zero much sooner and drift through it slowly.**
Robustness and sharpness are not in conflict here. They are the same curve seen at two resolutions.

This also explains why they could not have seen the crossing. Their exponents are accumulated over
the last K = 100 of 3000 steps (Figure 2 caption), against our 5000 with a bootstrap SE of 3e-4 to
1.8e-3 per point. At α = 1 the crossing happens inside 0.056% of the critical gain. No fixed gain
grid read at K = 100 resolves that.

---

## What changes with α is the shape of the curve, not only its slope

Visible in `research-new/figures/gain_transition/out/fig2_mle_per_alpha.png`: at α = 2 the exponent
rises monotonically through a single crossing. At α = 1 it climbs to near zero at the eigenvalue
instability, **drops back below**, and only crosses later at `g*_MLE`. Measured per unit rather than
off the median curve, on the combined run (2250 units, 15 α, 1572 kept; a superset of the run used
above, with identical numbers at the nine shared α):

| α | median dip floor | units where λ measurably falls from 1.05 to 1.2 | where the floor sits |
| --- | --- | --- | --- |
| 1.00 | −0.090 | 47% | `g/g*_eig` = 1.2 |
| 1.10 | −0.064 | 39% | 1.2 |
| 1.25 | −0.023 | 33% | 1.2 |
| 1.50 | −0.003 | 35% | 1.2 |
| 1.75 | −0.0002 | 18% | 1.05 |
| 2.00 | −0.0001 | 3.4% | 1.05 |

(`dip.py`, kept units only.) "Falls" means beyond 3 combined bootstrap SEs, so it is not noise. The
floor is each unit's minimum exponent over the rungs above its own instability. The fraction of
networks that show the dip runs from 47% to 3.4%: a change of shape, not a smooth quantitative trend.

**α = 1 stands alone in one respect.** At every other α the exponent pins to zero at the first rung
above the instability — the median at `g/g*_eig` = 1.05 is −0.0001 or smaller in magnitude. At α = 1
it undershoots, to −0.0223. That is also the one place where the first absolute moment of the weights
diverges, since `E|W|` is finite only for α > 1, so a row sum has no law of large numbers and a
single entry can dominate it. If anything here is a genuine boundary rather than a trend, that is the
candidate.

### The mechanism this points to

Above the instability the trajectory sits away from the origin, so the Jacobian is
`diag(tanh'(x))·W` rather than `W`. The dip is saturation eating the gain. The α-dependence then
follows from **who** saturates.

- **Gaussian**: the unstable eigenvector is spread over order N units. Each is displaced a little,
  `tanh'` falls slightly and uniformly, and the effective radius settles at about 1. That is the
  marginal plateau — the network organizes itself onto λ near zero and stays there.
- **Heavy-tailed**: the leading eigenvector is localized on the few units carrying mega-synapses.
  This is established for symmetric Lévy matrices and is a hypothesis for ours, which are not
  symmetric. The instability grows along that mode, drives those few units hard into saturation, and
  switches off the very entries that made `ρ(W₀)` large. The effective radius does not ease down, it
  collapses, so the exponent lands well below zero. Chaos then has to be reached by inflating the
  bulk, which needs much more gain.

A self-quenching instability against a self-organized marginal state. It also implies the two
critical points are far apart at α = 1 **because** of the dip, not alongside it.

### That implication checks out, with one caveat

Within each α, how deep a network dips predicts how much extra gain it needs to reach chaos:

| α | 1.00 | 1.15 | 1.25 | 1.50 | 1.75 | 1.90 | 2.00 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spearman ρ, dip depth vs `g*_MLE − g*_eig` | 0.64 | 0.78 | 0.74 | 0.76 | 0.61 | 0.38 | 0.22 |

All p < 0.01 (`dipcorr.py`). The correlation decays towards α = 2 because there is no dip left to
measure. **Caveat:** both numbers are read off the same λ(g) curve, so part of the correlation is
mechanical — a curve that sits lower at 1.2 must cross later. It is consistent with the mechanism,
not independent evidence for it.

Two artifacts ruled out: transient contamination, since warmup is 500 steps plus 200 alignment steps
against a relaxation time of about 20 steps at the closest rung; and basin hopping, since the start
state is fixed across gains within a network and multistable units are excluded.

### What would settle it

1. **Participation ratio of the leading eigenvector of `W₀` against that network's dip depth.** The
   non-circular version of the correlation above, and the same measurement already listed as gap 8.
2. **At the dip floor, check that the saturated units are the support of that eigenvector, and that
   `ρ(diag(tanh')·W)` equals `exp(λ)`.** If it does, the dip is entirely saturation and there is
   nothing else to look for.
3. **Prune the top 1% of weights and watch the dip vanish.** Xie's Appendix K already reports that
   this pruning moves their critical gain from 0.79 to 6.55 at α = 1, which is the same mechanism
   arriving from the other direction.

And the extrapolation: their Appendix D reports that below α = 1 the exponent goes non-monotone and
the dynamics settle back into a stable non-chaotic regime at large gain. That is this dip, deep
enough to win. Our α series is the continuum leading into it, and nobody has drawn that continuum.
It is a better reason to extend the sweep to α = 0.9 and 0.75 than gap 7 gives.

---

## What still stands against each measurement

Their conclusion survives. Their figure does not establish it, and our sharpest number is weaker
than it looks.

### Against Figure 2

**It cannot be used to read a slope.** Below a network's own instability the trajectory relaxes to
the origin, `tanh'(0) = 1`, so the tangent dynamics are exactly `W` and the exponent must equal
`ln(g ρ(W₀))` — slope 1 against `ln g`, for every α and every realization. Study s4 confirmed this
across all 1350 networks to within 4.58e-4. Averaging that branch over realizations keeps slope 1,
because the mean of `ln(g ρ_i)` is `ln g` plus a constant.

In their Figure 2A the α = 2 curve is a straight line in log `g` from 1e−2 up to about 0.9, which is
that branch. The α = 1 curve is bowed and stepped and has slope 1 nowhere. The difference is not
physics of the quiescent branch. It is 10 trials being averaged at fixed raw `g` while their
transition locations are spread by a coefficient of variation of 0.30 to 0.50 (their Appendix J), so
each curve point mixes realizations already past their own transition with realizations far below
theirs. They state exactly this mechanism for Figure 1B and do not carry it into Figure 2.

Two smaller ones, both acknowledged in the paper: the critical gain in Figures 2 and 3 is an average
over realizations read off a finite gain grid, which they note is an overestimate (Appendix F); and
the robustness and pruning panels use three trials against that same CV of about 0.5.

### Against our 669×

1. **The α = 1 slope is a lower bound, not a derivative.** Its bracket is tolerance-limited: median
   width 0.056% of `g*` against a stopping floor of 0.055%, with 52 of 85 kept units flagged. The
   chord is taken across an interval narrower than the run resolved, so the true slope is at least
   40 by an unknown factor. At α ≥ 1.9 no unit is tolerance-limited and the chord is genuine.
2. **At α = 1 the threshold sits below the measurement's own noise.** Median bootstrap SE at onset
   is 1.8e-3 against a 1e-3 threshold, so 63 of 85 kept units are resolved at under 1σ. The α = 1
   column carries the largest correction and is the least trustworthy.
3. **Exclusion is 21% and strongly α-dependent** — 65 of 150 at α = 1 against 1 of 150 at α = 2.
   Units are excluded when their crossing is not a single number, which is correlated with the very
   quantity being measured. The kept α = 1 sample is the subset with the cleanest crossings, which
   biases the sharpness estimate upward by an unknown amount. This is the weakest point in the
   comparison and it has not been quantified.
4. **One network size.** N = 2000 only. Their entire framing is finite-size, with the critical gain
   drifting as `1/(ln N)^(1/α)`, so we cannot say whether the tolerance at which the ordering
   inverts is stable in N.
5. **`acc_T = 5000`** gives a convergence bias of about −1e-4, which is 10% of the threshold.

---

## Suggested gaps

| # | Gap | What it settles | Cost |
| --- | --- | --- | --- |
| 1 | `W(ε)`: edge-of-chaos width against tolerance, per α | Both claims in one figure, and the tolerance where the ordering inverts | none, reads the v3 probes |
| 2 | Reproduce their Figure 2 from our 1350 networks, raw `g` then normalized | Whether the bow in their α = 1 curve is realization averaging | none |
| 3 | Sharpness statistics including the 283 excluded units | Our weakest point: 65 of 150 α = 1 units are dropped | none |
| 4 | Prevalence and depth of the dip below zero, per unit — **done, see above** | Done for α ≥ 1; what remains is the eigenvector test and α < 1 | none |
| 5 | Re-measure a subset with K = 100, their accumulation | How much of their "slow rise" is estimator noise | hours |
| 6 | N ∈ {500, 1000, 4000} at α ∈ {1, 1.5, 2} | Whether the 0.13 gap and the inversion tolerance are N-stable | a few days |
| 7 | Extend the sweep to α = 0.75 and 0.9 | Whether our α = 1 dip becomes their full non-monotonicity | a few days |
| 8 | Participation ratio of the leading eigenvector of `W₀` vs each network's gap | Whether `1/ρ` marks a localized mode rather than collective chaos | none, data in `research-old/weights_eigen/` |
| 9 | The same tolerance analysis on `D` rather than `λ` | Whether the dimensionality transition inherits the resolution dependence | Q1 reruns |
| 10 | PR against gain with K ≫ N, then subsampled | Their Figure 3C is biased low by s7's law, and nobody has subsampled | Q1 extension |
| 11 | `D(M)` on pruned vs unpruned networks at matched distance from criticality | Whether removing mega-synapses restores the s6 hyperbola at α < 2 | one sweep |

### The two worth doing first

**Gap 1 is the result.** Sweep the tolerance from 1e−4 to 1e−1, compute the span of gain over which
the median exponent stays inside it, and plot that span against α with one curve per tolerance. The
curves cross. Below the crossing tolerance the Gaussian network is the one that lingers at the edge;
above it, the heavy-tailed one. That single figure contains Xie's Section 4.2 and our Finding 3 as
two readings of the same surface, and it is a cleaner contribution than either. Caveat: at α = 1 the
bisection stopping floor is 0.055% of `g*`, so any tolerance that puts the width below that returns
a bound, not a measurement. Mark those points open.

**Gap 2 costs nothing and decides the figure question.** Pool the (raw `g`, λ) pairs over all 150
realizations at each α, plot mean and SD against log `g`, and put the same data beside it on
`g/g*_eig`. If the bow appears in the first panel and the clean `ln(g/g*_eig)` branch appears in the
second, the claim that their Figure 2 cannot be read for a slope stops being an argument and becomes
a demonstration.

### The gaps that are the thesis's own ground

Gaps 9 to 11 matter more than the Lyapunov dispute. The maximal Lyapunov exponent is not measurable
in vivo and the dimensionality of a subsample is, so the question that transfers is whether **the
dimensionality transition is also resolution-dependent in α** — and if it is, what tolerance an
experimentalist with M neurons and T samples is implicitly choosing. Xie never subsample; their
participation ratio is always over all N, with an accumulation window of K = 1050 at N = 1000, which
by s7's law is about 22% low at a PR of 300 and worse where the PR is larger. Since the PR is
largest at α = 2, their Figure 3C understates its own α separation. Redoing that measurement
properly and then subsampling it is untouched ground, and it is Aim 1.

---

## How to phrase it in the thesis

Not as a contradiction. As a resolution, with their result reproduced and extended.

A sentence that would survive a referee:

> Measured at matched distance from each network's own linear instability, our exponents reproduce
> the ordering reported by Xie et al. (2025): above the instability the heavy-tailed exponent is
> lower at every gain and rises more slowly, with the α = 1 median still negative at twice the
> critical gain where the Gaussian median has reached +0.06. The two accounts differ only in the
> tolerance used for "near zero". Within 1e−3 of zero the Gaussian marginal window spans 14.8% of
> the critical gain against 0.06% at α = 1; within 0.05 the ordering reverses. Heavy-tailed networks
> therefore hold a small but decisively negative exponent across a wide range of gain and then cross
> abruptly, rather than drifting through a broad marginal regime.

Three things to keep out of it:

- Do not quote "700× sharper" without saying it is a lower bound from a tolerance-limited bracket,
  or without the exclusion caveat.
- Do not use "edge of chaos" anywhere without stating the tolerance. That phrase is where the whole
  disagreement lives.
- Do not cite their critical gain as if it were `1/ρ(W₀)`. Their Equation 7 is an annealed result
  derived by redrawing `W` at each step; it coincides with the spectral criterion only at α = 2.

And one thing to put in: their Figure 3A, which finds fewer near-zero Lyapunov exponents as α
decreases, is independent support for the sharp-crossing picture, from inside the paper whose
Section 4.2 reads the other way.
