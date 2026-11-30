# RNN Subsampling Thesis — Project Review and Literature Scan

**Date:** 2026-11-30
**Author:** Gal Ashkenazi (drafted with Claude Code)
**Claude Doc:** https://claude.ai/artifact/6fMGZb64ruAT8VijCD622L

---

## Scope

This is a review of the repository as it stands on 2026-11-30, plus a literature scan around it. It is not a result: nothing here was re-run or re-computed.

What was read: the Q2 v3 findings file, the Q1 v2 (autonomous) findings file, the study READMEs s1 through s7, the Oct-10 PI notes, and the Xie et al. NeurIPS 2025 paper in full.

What was not read: the other PDFs in `deliberates/` (the Gaussian teaching paper, the scale-dependent measure paper, the window sampling paper, the Clark 2026 paper, the final proposal). The literature scan below therefore leans on abstracts and search results for every paper except Xie et al.

One consequence worth stating plainly: for the six papers read only at abstract level, no judgement is offered about their methods. An abstract cannot support that, and saying otherwise would be inventing it.

---

## What the project has established

The strongest pattern across the whole repository is that most of the heavy-tail effects found first turned out to be measurement artifacts, and the few that survived careful re-measurement are sharper than the originals.

### 1. A run of retractions, and what they are worth

Four separate findings have now been withdrawn or corrected:

| Original finding | What it actually was | Where |
| --- | --- | --- |
| Double zero-crossings of lambda rise with heavier tails (230/1350 networks) | Unresolved probes being forced to vote on a sign; 8/1350 survive | Q2 v3, s3 |
| Chaos onset located to high precision | lambda hugs zero over a wide band, so the precision was false | Q2 v3 |
| lambda(g) is a curve per network | The starting state was redrawn at every gain | s1, Q2 v3 |
| D rises steadily below onset | The driven run was measuring the input, not the network | Q1 v2 |
| PR(N) measured at T = 10,000 | At N much larger than T the recording length caps PR, by up to 4x at N = 32,000 | s7 |

This is worth a thesis chapter in its own right, not an appendix. Every one of these artifacts would bite anyone measuring dimensionality near criticality in real data, where the recording is short, the sign of an exponent cannot be checked, and the state cannot be reset. A chapter on which measurements survive subsampling, and which checks caught the failures, is defensible, original and already done.

### 2. The gap between the two critical points is additive

Q2 v3's first finding is the one most likely to be misreported, so it is worth stating in the form that survives scrutiny.

| alpha | median g*_eig | median gap (g*_MLE − g*_eig) | median ratio |
| --- | --- | --- | --- |
| 1.00 | 0.171 | 0.157 | 1.878 |
| 1.25 | 0.269 | 0.126 | 1.472 |
| 1.50 | 0.381 | 0.131 | 1.338 |
| 1.75 | 0.502 | 0.129 | 1.252 |
| 2.00 | 0.694 | 0.121 | 1.174 |

The ratio spans 1.17 to 1.88, a 60% range. The gap stays near 0.13 in gain units at every alpha, varying by about 13%. The ratio moves only because g*_eig grows fourfold from alpha = 1 to alpha = 2.

So the claim is not that the eigenvalue criterion fails worse for heavy tails. It is that the criterion sits a roughly fixed distance below chaos onset, and heavy-tailed networks have a small g*_eig, so the same distance is proportionally larger there. Section 4 revisits whether g*_eig is the right reference point at all.

### 3. Under random sampling, D(M) carries exactly one number

Study s6 derived the identity, and Q1 v2 confirmed it on autonomous data: D(M) = 1/(1/M + 1/D_inf), where D_inf is a single number per network. Solving for D_inf separately at each of nine values of M gives the same answer every time, within 4 to 16%.

Two consequences, and they point in opposite directions.

The bad news is that Q1 as originally framed is nearly closed. The *form* of D(M) cannot differ between regimes under random sampling, because there is no freedom in it to differ. Only D_inf changes. The familiar "dimensionality grows with the number of neurons recorded" is a property of random sampling, not of the dynamics.

The good news is that this makes a clean null model for Aim 2. Any departure from the hyperbola under contiguous window sampling is spatial information, measured against a law with no free parameters. That is a much stronger test than comparing two fitted curves.

Study s7 is the same fact seen from another side: N is not identifiable from subsets, because both candidate formulas depend only on the mean squared pairwise correlation c. The subsets add nothing beyond the PR of all recorded units.

### 4. Dimensionality takes off with chaos, not with the eigenvalue instability

Q1 v2, autonomous, alpha = 2, D at full sampling:

| region | gain range | D |
| --- | --- | --- |
| below g*_eig | 0.49 to 0.66 | no activity; no measurement exists |
| the marginal plateau (7 rungs) | 0.69 to 0.80 | 2.0 to 2.2, flat |
| chaotic | 0.84 to 1.61 | 4.4 rising to 533 |

Across a 16% span of gain the autonomous dimensionality does not move at all, then climbs more than two orders of magnitude. Q2 v3 found lambda hugs zero over about 15% of the gain axis at alpha = 2; this says that stretch is not only marginal in its exponent but low-dimensional in its activity.

This is a better answer to "how does dimensionality depend on closeness to criticality" than the old peak-at-g/g*-equals-1 framing, and it agrees with the earlier observation that no sharp peak was ever visible.

The D = 2 plateau is probably the slowest complex-conjugate eigenpair of W losing stability, since a fixed point would give D = 1. That is flagged as unconfirmed in the findings file and is an hour's work to check.

### 5. The driven measurement has a different shape, and in-vivo data is driven

Paired on identical W at identical g, D at M = 2000:

| rung | g | driven (sigma = 0.01) | autonomous |
| --- | --- | --- | --- |
| eig x 0.7 | 0.485 | 1557 | no activity |
| eig x 0.85 | 0.589 | 1038 | no activity |
| eig x 0.95 | 0.659 | 501 | no activity |
| g*_eig | 0.693 | 84 | 2.0 |
| u = 0.05 | 0.699 | 7.5 | 2.0 |
| g*_MLE | 0.802 | 2.6 | 2.2 |
| mle x 1.35 | 1.083 | 229 | 233 |

Deep in chaos the drive is irrelevant: the two agree to 1 to 2%. Below onset the driven number is the dimensionality of the input passed through a stable linear filter, and it collapses by a factor of 200 as the slowest mode starts to dominate the filtered noise.

That dip-then-rise is the shape a real recording would show, so it matters more for Aim 3 than the autonomous curve does. It has only been measured at one input strength (sigma = 0.01), and its depth must depend on that. A sweep over sigma is cheap and should happen before any in-vivo fitting.

### 6. Open risks

1. **Theory and simulation disagree for alpha < 2.** Study s5's closed form sits 25 to 45% above the simulated lambda_1, and the simulations creep up by about +0.015 per doubling of N with no sign of converging. Any comparison across alpha at fixed N = 2000 inherits this.
2. **Q1 v2 is alpha = 2 only**, and its g*_MLE rung is mislabelled: it is anchored on Q2 v2, which put onset lower than v3 does, so that rung is probably still inside the plateau. Re-anchoring costs no simulation, since `u_v3` is already saved per unit.
3. **One initial condition per network** in Q1 v2. Q2 v3 found genuine start-state multistability near onset at low alpha, so extending Q1 to alpha < 2 needs several starts per network.
4. **Studies s5, s6, s7, Q2 v3 and Q1 v2 are uncommitted.** That is the largest single risk in the repository right now.

---

## Literature scan

Seven papers, compared by what problem they attack (WHY), how they attack it (HOW), and what they got (WHAT). Xie et al. was read in full and has its own section below; the rest were read at abstract level only, so no judgement about their methods is offered.

### Manley et al., *Neuron* 112:1694-1709 (2024)

- **WHY:** Whether measured dimensionality saturates, or whether earlier reports of saturation were a limit of how many neurons could be recorded at once.
- **HOW:** Light-beads microscopy of up to about 1 million neurons across mouse dorsal cortex.
- **WHAT:** Dimensionality kept growing with neuron count, with no saturation anywhere in that range. Half the variance sits in 16 behaviour-correlated dimensions; the growth comes from ensembles with no behavioural or sensory correlate.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- Source: https://www.biorxiv.org/content/10.1101/2024.01.15.575721v1.full.pdf+html

### Recanatesi et al., *Patterns* 3(8) (2022)

- **WHY:** A single participation-ratio number hides how dimensionality changes with the scale at which you look.
- **HOW:** A scale-dependent generalisation of PR that interpolates between the correlation dimension at small scales and PR globally.
- **WHAT:** The PR version stays roughly constant across scales, which they attribute to finite data. This paper's supplement is the source of the two-number covariance form used in study s6. A 2025 follow-up (arXiv 2509.26560) reports that PR estimators carry substantial finite-sample bias, which is the same effect s7 found as a recording-length cap.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- Source: https://www.biorxiv.org/content/10.1101/2020.12.19.423618v3.full.pdf+html

### Xie, Mihalas and Kuśmierz, NeurIPS 2025

- **WHY:** Most RNN theory assumes Gaussian connectivity, but measured synaptic weights are heavy-tailed, and mean-field theory predicts that Lévy networks are always chaotic, which finite networks are not.
- **HOW:** Lévy alpha-stable weights with tanh activation, an annealed (redrawn-weights) analysis giving a closed form for the critical gain, validated against quenched simulations at N = 1000, 3000 and 10,000.
- **WHAT:** Finite networks do have a sharp quiescent-to-chaotic transition. Heavy tails give a broader near-critical gain regime but compress the attractor onto a lower-dimensional manifold, measured by both Lyapunov dimension and PR.
- **Method weaknesses:** see the dedicated section below.
- Source: the PDF in `deliberates/`; also https://arxiv.org/html/2505.09816v2

### Kuśmierz, Ogawa and Toyoizumi, *PRL* 125:028101 (2020)

- **WHY:** Gaussian networks have an abrupt transition to chaos and cannot reproduce the low activity levels seen biologically.
- **HOW:** Cauchy (alpha = 1) weights with threshold neurons, checked in binary and leaky integrate-and-fire simulations.
- **WHAT:** A continuous transition to chaos, with avalanches at the edge. This is the alpha = 1 anchor for the sharpness question, and the paper Xie et al. is arguing against on finite-size grounds.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- Source: https://arxiv.org/pdf/1910.05780

### Dahmen et al., preprint (2020-2021)

- **WHY:** What sets the dimensionality of activity across different brain areas.
- **HOW:** A theory in which one number, the effective recurrent strength, determines dimensionality, applied to Neuropixels recordings.
- **WHAT:** Dimensionality maps one-to-one onto that single recurrence number, and local connection motifs shift it. This is the closest existing statement of the "one number per network" result that study s6 derived independently for subsampling.
- **Method weaknesses:** not assessed (read scope: abstract_only). Note this is a preprint whose versions differ in title and scope.
- Source: https://www.biorxiv.org/content/10.1101/2020.11.02.365072.full.pdf

### Wilting and Priesemann, *Nat Commun* 9 (2018)

- **WHY:** Subsampling biases estimates of how close a system is to instability, usually making it look safer than it is.
- **HOW:** A subsampling-invariant estimator for the branching parameter, built from a multistep regression.
- **WHAT:** Spatial subsampling severely underestimates the risk of instability, but the effective gain can still be recovered from a tiny fraction of units. This is the nearest precedent for the "recover a network property from a subset" idea in study s7, and the clearest template for Aim 3.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- Source: https://arxiv.org/abs/1608.07035v2

### Fontenele et al., *Sci Adv* 10:eadj9303 (2024)

- **WHY:** Published reports of criticality in awake spiking data contradict each other.
- **HOW:** Awake mouse motor cortex, with temporal coarse-graining and dimensionality reduction applied together.
- **WHAT:** A low-dimensional subspace showing clear critical fluctuations sits inside an orthogonal high-dimensional desynchronised one. This is a candidate answer to "which gain is the critical one" in real data, where the gain cannot be set.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- Source: https://www.biorxiv.org/content/10.1101/2023.01.05.522896.full.pdf

### What the scan did not find

No paper compares contiguous-window sampling against random sampling of neurons in a spatially structured network. The nearest, Voges and Perrinet (2012, https://dx.doi.org/10.3389/fncom.2012.00041), varies spatial connectivity but not the sampling. No direct awake-versus-anaesthetised comparison of participation ratio on spiking data turned up either.

Both gaps favour Aim 2 and Aim 3, but both searches were shallow. The `window_sampling_paper.pdf` and `scale_dependent_measure.pdf` already sitting in `deliberates/` should be checked before either gap is claimed in writing.

---

## Xie et al. 2025, read in full

This is the paper the model comes from, and reading it closely changes the picture in four ways. One of its headline claims appears to conflict with Q2 v3, one of its appendices independently confirms a Q1 result, and two of its findings open concrete next experiments.

### 1. Their g* is not the g*_eig the project uses

Their critical gain (their Eq. 14-15) is

```latex
g^* = \exp\left(-\langle \Xi_{N,\alpha}\rangle\right), \qquad \Xi_{N,\alpha} = \frac{1}{\alpha}\ln\left(\frac{1}{N}\sum_{j=1}^{N}|z_j|^{\alpha}\right), \quad z_j \sim L_\alpha(1)
```

This is an **annealed** result: it is derived by redrawing W at every time step, which turns the problem into a scalar Kesten process. It is not the spectral radius criterion. At alpha = 2 the two coincide (their formula gives 1/sqrt(2) = 0.707, the project's median g*_eig is 0.694), which is why nothing looked wrong in the Gaussian case.

Their Appendix J then says, in their own words, that the annealed prediction underestimates the true mean over quenched realizations, and that the quenched transition scales like 1/ln N.

This matters for the open `weights_eigen` thread. The suspicion recorded there was that Xie's Eq. 7 is miscalibrated for heavy tails. It is not miscalibrated; it is answering a different question. For alpha < 2 the eigenvalue spectrum of a Lévy matrix is unbounded, so rho(W0) is set by a few extreme entries rather than by the bulk, and 1/rho(W0) is the point where one localized mode goes unstable, not where collective chaos starts. That is a natural explanation for eigenvalues looking "condensed toward the centre" at nominal g/g* = 1, and it would explain why the gap to chaos onset is a roughly fixed additive quantity.

It is a hypothesis, not a result. The test is cheap and the data already exists: compute the participation ratio of the leading eigenvector of W0 per network, and check whether its localization predicts that network's gap. The saved spectra in `research-old/weights_eigen/` are enough.

### 2. Their "slower transition" and Q2 v3's "700x sharper" are in direct conflict

> **Superseded, same day.** Re-measured on our own ladder at matched `g/g*_eig`, their ordering
> holds: above the instability the heavy-tailed exponent is lower at every gain and rises more
> slowly. The two claims use tolerances three orders of magnitude apart for "near zero", and the
> ordering inverts between them. Read
> `sharpness_comparison_vs_xie_2026-11-30.md` instead of the rest of this subsection.

Their Section 4.2 says Gaussian networks show a steep rise in the exponent with gain while heavier-tailed ones rise gradually, staying near the edge of chaos over a wider range. Q2 v3 found the opposite: the local slope at the crossing is about 41 at alpha = 1 against about 0.06 at alpha = 2, and the marginal window is about 15% of the gain axis at alpha = 2 against under 1% at alpha = 1.

There are two concrete reasons to think the project's version is the better-controlled measurement, and both come from the paper itself.

**Their comparison averages over realizations at raw gain.** Figure 2's curves are means over 10 trials plotted against g, with no per-realization normalization. Their Appendix J reports that the coefficient of variation of g* at alpha = 1 is 0.30 to 0.50, while the Gaussian g* sits at 0.91 at every N and every seed. So the heavy-tailed curves are smeared across a 30 to 50% spread in transition location and the Gaussian one is not. They state the mechanism explicitly for Figure 1B, where individual realizations transition sharply but the average looks smooth; they do not carry that caveat into the alpha comparison.

**Their own Figure 3A points the other way.** It reports that as alpha decreases, the number of Lyapunov exponents near zero decreases, which they call a compression of the slow manifold. Fewer near-marginal modes is what a sharp transition looks like. So Figure 2's text and Figure 3A's result are in tension inside the paper, and Q2 v3's per-realization measurement resolves it in favour of Figure 3A.

There is also a third discrepancy worth chasing, because it is a clean factual disagreement rather than an interpretation. Below the instability the tangent dynamics are exactly W, so the exponent must equal ln(g * rho(W0)) and must have slope 1 against ln g, for every alpha. Study s4 confirmed this across all 1350 networks to within 4.6e-4. Their Figure 2's alpha = 1 curve does not have slope 1 below its transition; it bends and flattens. One of the two measurements is wrong there, and the project's has an error bound on it.

### 3. Their Appendix E independently reproduces the Q1 driven result

Under a small Gaussian drive of variance 0.01 (the same sigma = 0.01 the project uses), their Figure 6C reports that PR traces a U shape against gain: high at low gain, dipping near the transition, rising afterwards. Their explanation is the project's explanation almost word for word, namely that weak noise drives independent fluctuations at low gain, recurrence compresses activity near the transition, and chaos expands it afterwards.

That is Q1 v1's driven curve, found independently. It is a genuine validation and should be cited as one. The project's version is also the better one: it is paired against an autonomous measurement on identical W at identical g, so it can say that the driven number below onset *is* the input's dimensionality rather than a weaker measurement of the network's, and it resolves the dip to a factor of 200 (1557 down to 7.5) rather than roughly a factor of 4.

### 4. Mega-synapses are the mechanism, and that connects to s6

Appendix K prunes recurrent weights by magnitude. Removing the top 1% of weights makes the slow transition vanish and pushes g* from 0.79 to 6.55 at alpha = 1. Removing the bottom 95% changes very little. So a handful of extreme weights carries both the robustness and the low dimensionality.

This is the same mechanism study s6 ran into from the other side: covariance-based PR fails for alpha < 2 because rare huge-variance neurons decide what a subset's dimensionality looks like. It suggests a sharp experiment described in the continuation section.

### 5. What they do not do

They never subsample. Dimensionality is always measured on all N units, at matched gain. Sections 3.4, 4.3 and Appendices I and K are where a subsampling analysis would sit, and there is none in any of them. The entire D(M) question, and therefore Aims 1 and 2, is untouched by this paper. That is good news for the thesis and worth saying plainly in the proposal.

### Method weaknesses

Simulation and theory paper; read scope: full text including all appendices.

- **The alpha comparison in Figure 2 averages over realizations at raw gain, with no per-realization normalization of the gain axis.** This distorts the comparison whenever the scatter in transition location differs across the conditions compared, which their own Appendix J shows it does, by 0.30 to 0.50 at alpha = 1 against a self-averaging Gaussian value. [author-acknowledged for the mechanism, section: 4.1.1 and Figure 1 caption; reader-inferred that it affects the Figure 2 alpha comparison]
- **PR is computed with an accumulation window barely longer than N** (K = 1050 for N = 1000, Appendix I). Study s7's law, that 1/PR measured over T steps equals 1/PR plus 1/T, puts a PR of 300 at about 230 under that window, a 22% underestimate, and the bias grows with the true PR. Since PR is largest for alpha = 2, this compresses the very alpha separation they report, so their qualitative conclusion survives but their PR numbers are not quantitative. [author-acknowledged for the K > N requirement, section: Appendix I; reader-inferred for the bias magnitude]
- **g* in Figures 2 and 3 is an average over realizations, reused across seeds**, and they note it is overestimated because the gain grid is finite. A finer bisection is exactly what Q2 v3 did. [author-acknowledged, section: Appendix F]
- **Ten trials per condition, three for the robustness and pruning figures.** With a coefficient of variation near 0.5 at alpha = 1, three trials cannot separate a condition effect from realization scatter, which bears on the pruning results in Appendix K. [author-acknowledged for the counts, section: figure captions; reader-inferred for the consequence]
- **Untrained, homogeneous rate units**, with no spiking, Dale's law, cell-type diversity or plasticity. [author-acknowledged, section: Discussion]
- Checked and not found: any analysis of subsampling, of spatial structure, or of recording length as an experimental variable. Sections checked: 3.3, 3.4, 4.1-4.3, Discussion, Appendices A-M.

---

## Cross-paper synthesis

**The common WHY.** Every paper here is asking one question in different clothes: does what we measure from a part of a system tell us about the whole. Manley asks it of neuron count, Recanatesi and Wilting of the estimator, Xie of the weight statistics, Fontenele of the time scale, Dahmen of the connectivity.

**The divergent HOW.** The approaches barely overlap. Manley scales the recording up to a million neurons. Recanatesi and Wilting fix the estimator and leave the recording alone. Xie changes the weight distribution and measures everything at full sampling. Fontenele coarse-grains in time. Only this project varies the sampling, the tail weight and the gain together, which is why the Aim 2 question is genuinely unoccupied.

**The strongest WHAT.** Two results are solid enough to build on. Wilting and Priesemann showed that a collective property can be recovered without bias from a tiny fraction of units, provided the estimator is designed for it. Xie et al. showed that heavier tails lower attractor dimensionality, and that a handful of extreme weights causes it. Study s6's hyperbola is the third: it is an exact identity, not a fit, and it says random subsampling has no information in it beyond one number.

**The unresolved gap.** Nobody has measured what happens to dimensionality under contiguous spatial sampling near criticality. Manley samples a huge population but does not vary how it is sampled. Xie varies the statistics but never subsamples. Wilting subsamples but measures a branching parameter, not dimensionality. That gap is the thesis, and the hyperbola makes it testable against a null model with no free parameters.

**One tension to be honest about.** Manley reports dimensionality growing without bound in a real cortex, and study s7 reports PR/N holding at 0.11 to 0.16 at every N up to 32,000 in these models, which is also unbounded growth. But the hyperbola says that under random sampling, the growth of D with M is a property of the sampling, not of the dynamics. Reconciling those three statements is a thesis-level question in itself, and the honest answer is that PR is the wrong statistic to settle it with. The spectrum shape is the right one.

---

## Ideas for continuation

Ordered by cost. The first five are cheap and several use data that already exists.

### Costs nothing new to compute

1. **Commit s5, s6, s7, Q2 v3 and Q1 v2, and re-anchor Q1 on `u_v3`.** The re-anchoring is a read-time recompute; `g_star_mle_v3` and `u_v3` are already saved per unit. The uncommitted state is the single largest risk in the repository.
2. **Test whether the leading eigenvector of W0 is localized, and whether its localization predicts the gap.** This is the direct test of the explanation in section 4 for why g*_eig sits a fixed distance below chaos onset. The saved spectra in `research-old/weights_eigen/` are enough, and a positive result closes an open thread and explains Q2 v3's main finding at the same time.
3. **Revive `near_zero_mass` and plot it against alpha.** Those metrics already measure the density of Lyapunov exponents near zero from saved spectra. That is exactly the quantity in Xie's Figure 3A, and it is the bridge between their compressed-slow-manifold result and Q2 v3's transition-window width. If the two agree, the sharpness disagreement in section 4 is settled from inside their own framework.
4. **Confirm the D = 2 plateau is one complex eigenpair.** An hour's work against the eigenvalues, it gives a clean figure, and it predicts that the plateau should shrink with alpha in step with the Q2 v3 window widths.
5. **Recompute any PR where N is comparable to or larger than T using split halves.** Study s7 established the correction and found it unbiased. Worth a short methods note, since Xie et al. is also exposed to it.

### One short simulation each

6. **Sweep the input strength sigma in the driven Q1 run.** The driven dimensionality dips by a factor of 200 near onset, and the depth of that dip must depend on sigma. This is the only observable so far that is measurable in vivo without knowing the Lyapunov exponent, so it needs characterising before Aim 3 rather than after.
7. **Extend Q1 v2 to alpha < 2 and plot D_inf against `u_v3`.** This is the direct test of Xie's central claim that heavier tails give lower dimensionality, measured per realization and anchored on each network's own onset rather than on raw gain. Use several starting states per network, since Q2 v3 found genuine multistability near onset at low alpha.
8. **Prune the top 1% of weights and re-run s6.** Xie's Appendix K shows that removing the largest weights abolishes the heavy-tail behaviour. Study s6 found that covariance-PR fails for alpha < 2 because rare huge-variance neurons dominate a subset. If pruning the mega-synapses makes the two-number covariance form fit again, that identifies the mechanism of the subsampling failure, which is a result in its own right and connects the two projects directly.
9. **Close the s5 finite-size gap, or bound it.** Their Appendix B derives that the critical gain decays like 1/(ln N)^(1/alpha), which is logarithmic and therefore effectively never converges. That may be the explanation for why s5's simulations creep upward with no limit in sight, and if so the honest move is to stop chasing convergence and state the bound instead.

### The thesis's main line

10. **Make spatial sampling the core of Aim 2, with the hyperbola as the null.** Random sampling yields one number, so any departure under contiguous window sampling is spatial information measured against a parameter-free prediction. The natural observables are the window-minus-random gap in D at matched M, and the correlation length read off how the mean squared pairwise correlation falls with distance. This is a stronger design than fitting and comparing two curves, and the scan found nobody occupying it.
11. **Use spectrum shape, not PR, to engage with Manley et al.** PR is constructed to saturate, so it cannot in principle show the unbounded growth they report. The SVCA log-log slope can, it was already found to flatten with lower alpha, and a power-law spectrum with an alpha-dependent exponent is a concrete bridge between this model and their data.
12. **Pick in-vivo observables that survive subsampling.** From s7, the recoverable quantities are the mean squared pairwise correlation and the variance inequality, not N and not PR(N). Both should be reported with the recording length stated, since PR is capped near T. For N, use the probe geometry rather than trying to infer it.

### Worth raising with the PI

The retraction chapter in section 2 above is, in my reading, the most defensible original contribution currently in the repository, and it is already finished. It would be worth asking whether it should be framed as a methods chapter of the thesis rather than kept as supporting material, particularly since several of the artifacts it catches would also affect published work in this area.
